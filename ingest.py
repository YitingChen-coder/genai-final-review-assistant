"""Build the FAISS index from data/*.pdf

one chunk = one slide. slides are short anyway and this way the citation
"Lecture 5, p.12" points to an exact page.

usage: python ingest.py
"""
import json
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from langchain_core.documents import Document

from rag import DATA_DIR, INDEX_DIR, embeddings, lecture_name
from safety import screen

# section title slides like "PROMPT ENGINEERING 72" have almost no text, skip them
MIN_CHARS = 40

load_dotenv()

# lecture 4a has this watermark on every page, it would make all those slides look similar
WATERMARK = "Property of Michael Spertus — Do not distribute"


def clean(text):
    text = text.replace(WATERMARK, " ")
    return " ".join(text.split())


def load_slides():
    """every slide with real text, from all PDFs in data/"""
    docs = []
    stats = {}
    for pdf in sorted(DATA_DIR.glob("*.pdf")):
        lec = lecture_name(pdf)
        pages = PyPDFLoader(str(pdf)).load()
        kept = 0
        for p in pages:
            text = clean(p.page_content)
            if len(text) < MIN_CHARS:
                continue
            docs.append(Document(page_content=text, metadata={
                "lecture": lec, "page": p.metadata["page"] + 1, "source": pdf.name}))
            kept += 1
        stats[lec] = {"pages": len(pages), "indexed": kept}
        print(f"{lec:12s} {pdf.name:20s} pages={len(pages):3d} indexed={kept:3d}")
    return docs, stats


def build():
    docs, stats = load_slides()
    if not docs:
        raise SystemExit("no text found, put the lecture PDFs in data/")

    # keep prompt injections out of the index (see safety.py)
    use_llm = bool(os.getenv("OPENAI_API_KEY"))
    if not use_llm:
        print("no OPENAI_API_KEY: only the regex injection check runs")
    flagged = screen([d.page_content for d in docs], use_llm=use_llm)
    skipped = []
    for i in sorted(flagged):
        d = docs[i]
        skipped.append({"lecture": d.metadata["lecture"], "page": d.metadata["page"],
                        "by": flagged[i], "text": d.page_content[:150]})
        stats[d.metadata["lecture"]]["indexed"] -= 1
        print(f"!! skipped {d.metadata['lecture']} p.{d.metadata['page']} (possible prompt injection, {flagged[i]})")
    docs = [d for i, d in enumerate(docs) if i not in flagged]

    INDEX_DIR.mkdir(exist_ok=True)
    FAISS.from_documents(docs, embeddings()).save_local(str(INDEX_DIR))
    (INDEX_DIR / "stats.json").write_text(json.dumps(stats, indent=2))
    (INDEX_DIR / "flagged.json").write_text(json.dumps(skipped, indent=2))
    print(f"\nindexed {len(docs)} slides -> {INDEX_DIR.name}/")
    return stats


if __name__ == "__main__":
    build()
