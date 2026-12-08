import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "faiss_index"

# multilingual so chinese questions work too. runs locally
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# don't let one slide blow up the prompt
MAX_CHARS = 1200

# bm25 hits added on top of the dense top k (tried RRF first, it lost the main RAG slide)
EXTRA_KEYWORD_HITS = 2


def lecture_name(path):
    # 'Lecture-03.pdf' -> 'Lecture 3', 'lecture_4a.pdf' -> 'Lecture 4a'
    m = re.search(r"(\d+[ab]?)", path.stem, re.IGNORECASE)
    if m:
        return "Lecture " + m.group(1).lstrip("0")
    return path.stem


@lru_cache(maxsize=1)
def embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL,
                                 encode_kwargs={"normalize_embeddings": True})


@lru_cache(maxsize=1)
def load_index():
    if not INDEX_DIR.exists():
        raise FileNotFoundError("faiss_index/ not found, run `python ingest.py` first")
    return FAISS.load_local(str(INDEX_DIR), embeddings(), allow_dangerous_deserialization=True)


def tokenize(text):
    # drop hyphens first so "CO-STAR" and "COSTAR" become the same word
    text = text.lower().replace("-", "")
    return re.findall(r"[a-z0-9]+", text)


@lru_cache(maxsize=1)
def all_docs():
    # same order as the vectors in faiss
    db = load_index()
    return [db.docstore.search(db.index_to_docstore_id[i]) for i in range(db.index.ntotal)]


@lru_cache(maxsize=1)
def bm25():
    return BM25Okapi([tokenize(d.page_content) for d in all_docs()])


def search(query, k=4, lecture=None, mode="hybrid"):
    # score is always cosine, even for the bm25 hits
    db = load_index()
    docs = all_docs()
    ok = [i for i, d in enumerate(docs) if lecture is None or d.metadata["lecture"] == lecture]

    # only ~400 slides so just score all of them
    q = np.array(embeddings().embed_query(query))
    vectors = db.index.reconstruct_n(0, db.index.ntotal)
    cosine = vectors @ q
    top = sorted(ok, key=lambda i: -cosine[i])[:k]

    if mode == "hybrid":
        kw = bm25().get_scores(tokenize(query))
        kw_rank = [i for i in sorted(ok, key=lambda i: -kw[i]) if kw[i] > 0]
        top += [i for i in kw_rank if i not in top][:EXTRA_KEYWORD_HITS]

    results = []
    for i in top:
        results.append({
            "lecture": docs[i].metadata["lecture"],
            "page": docs[i].metadata["page"],
            "score": round(float(cosine[i]), 3),
            "text": docs[i].page_content[:MAX_CHARS],
        })
    return results


def lecture_slides(lecture):
    db = load_index()
    docs = [d for d in db.docstore._dict.values() if d.metadata["lecture"] == lecture]
    docs.sort(key=lambda d: d.metadata["page"])
    return [{"lecture": lecture, "page": d.metadata["page"], "text": d.page_content} for d in docs]


def list_lectures():
    names = {d.metadata["lecture"] for d in load_index().docstore._dict.values()}
    # sort by number then letter: 3, 4a, 4b, 5 ...
    return sorted(names, key=lambda n: (int(re.search(r"\d+", n).group()), n))


def format_sources(hits):
    # delimiters around each slide
    if not hits:
        return "NO_RESULTS"
    parts = []
    for h in hits:
        # so a pdf can't close the tag itself
        text = re.sub(r"</?\s*slide[^>]*>", "[tag removed]", h["text"], flags=re.IGNORECASE)
        parts.append(f'<slide lecture="{h["lecture"]}" page="{h["page"]}">\n{text}\n</slide>')
    return "\n\n".join(parts)
