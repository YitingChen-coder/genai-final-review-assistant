"""Retrieval part: embeddings + FAISS index over the lecture PDFs."""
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

# multilingual model so I can ask in Chinese even though slides are English.
# it runs locally, so the slides are not sent anywhere when building the index
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# don't let one slide blow up the prompt
MAX_CHARS = 1200

# hybrid search: dense top-k, plus up to this many extra keyword (BM25) hits.
# first tried reciprocal rank fusion (RRF), but it pushed the main RAG definition slide
# out of the top 4. this way the dense results are always kept.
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
    # docs in the same order as the vectors inside the faiss index
    db = load_index()
    return [db.docstore.search(db.index_to_docstore_id[i]) for i in range(db.index.ntotal)]


@lru_cache(maxsize=1)
def bm25():
    return BM25Okapi([tokenize(d.page_content) for d in all_docs()])


def search(query, k=4, lecture=None, mode="hybrid"):
    """slides for the query, each with lecture/page/score.

    mode="dense": top-k by embeddings only
    mode="hybrid": the same top-k, plus up to EXTRA_KEYWORD_HITS slides that BM25 ranks
                   highest but embeddings missed (helps with acronyms / exact terms)
    score is always the cosine similarity, so the refusal threshold means the same thing
    """
    db = load_index()
    docs = all_docs()
    ok = [i for i, d in enumerate(docs) if lecture is None or d.metadata["lecture"] == lecture]

    # the corpus is small (~400 slides) so just score everything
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
    """all indexed slides of one lecture, in page order (for summary / quiz)"""
    db = load_index()
    docs = [d for d in db.docstore._dict.values() if d.metadata["lecture"] == lecture]
    docs.sort(key=lambda d: d.metadata["page"])
    return [{"lecture": lecture, "page": d.metadata["page"], "text": d.page_content} for d in docs]


def list_lectures():
    names = {d.metadata["lecture"] for d in load_index().docstore._dict.values()}
    # sort by number then letter: 3, 4a, 4b, 5 ...
    return sorted(names, key=lambda n: (int(re.search(r"\d+", n).group()), n))


def format_sources(hits):
    # put each slide inside its own tag so the model knows where one ends (delimiters, lecture 5)
    if not hits:
        return "NO_RESULTS"
    parts = []
    for h in hits:
        # a PDF could contain "</slide>" to break out of the tag and fake instructions
        text = re.sub(r"</?\s*slide[^>]*>", "[tag removed]", h["text"], flags=re.IGNORECASE)
        parts.append(f'<slide lecture="{h["lecture"]}" page="{h["page"]}">\n{text}\n</slide>')
    return "\n\n".join(parts)
