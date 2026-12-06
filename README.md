# GenAI Final Review Assistant

A study helper for MPCS 52700. Load the lecture PDFs, then:
- **Ask** questions about the course and get answers with slide citations (Lecture X, p.Y)
- **Quiz me** – multiple choice practice questions for a lecture or topic, auto graded
- **Lecture summary** – a review sheet for one lecture

Built with LangGraph + RAG (FAISS) + Streamlit + OpenAI.

**Presentation video:** [Google Drive](https://drive.google.com/file/d/1pntPrjv4R3JvoOrq77KVuvOzXhes1exf/view?usp=drive_link)

## Setup
```bash
uv venv --python 3.12 .venv        # or python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # put your OPENAI_API_KEY in .env
```
Models are picked per step in `graph.py` (`MODELS`). Set `ROUTER=off` in `.env` to use the strong model for everything.

## Slides
The lecture slides belong to the instructor, so they are **not** in this repo.
Put your own copies in `data/` (or upload them in the app sidebar), then:
```bash
python ingest.py      # builds faiss_index/ locally
streamlit run app.py
```

## Files
| file | what it does |
|---|---|
| `ingest.py` | PDF -> one chunk per slide -> local embeddings -> FAISS |
| `rag.py` | search, get all slides of a lecture |
| `prompts.py` | all prompts |
| `graph.py` | LangGraph: classify -> qa / quiz / summary / homework / off_topic, model router, citation check |
| `safety.py` | prompt injection screening for uploaded slides (regex + LLM screen + LLM confirm) |
| `app.py` | Streamlit UI |
| `eval/` | `run_eval.py` (retrieval, refusal, routing), `router_cost.py` (router on vs off), `rai_eval.py` (citations, homework, prompt injection) |

Quick test without the UI: `python graph.py "what is RAG?"`
