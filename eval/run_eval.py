"""Evaluate the assistant on eval/questions.jsonl

part 1 (no API key needed): retrieval
  - hit@k: is one of the expected slides in the top k results?
  - off-topic questions: is the best score below MIN_SCORE (so we refuse)?
part 2 (needs OPENAI_API_KEY): does the classifier pick the right route?

usage: python eval/run_eval.py [--k 4] [--mode hybrid|dense] [--no-llm]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from graph import MIN_SCORE, classify  # noqa: E402
from rag import search  # noqa: E402

rows = [json.loads(line) for line in open(Path(__file__).parent / "questions.jsonl")]

parser = argparse.ArgumentParser()
parser.add_argument("--k", type=int, default=4)
parser.add_argument("--mode", default="hybrid", choices=["hybrid", "dense"])
parser.add_argument("--no-llm", action="store_true", help="only run the retrieval part")
args = parser.parse_args()

# ---------- part 1: retrieval ----------
print(f"== retrieval, mode={args.mode} (hit@{args.k}) ==")
hits = total = 0
for r in rows:
    if r["route"] != "qa":
        continue
    total += 1
    results = search(r["question"], k=args.k, mode=args.mode)
    found = [(h["lecture"], h["page"]) for h in results]
    ok = any(h["lecture"] == r["lecture"] and h["page"] in r["pages"] for h in results)
    hits += ok
    mark = "OK  " if ok else "MISS"
    print(f"{mark} {r['question'][:60]:60s} -> {found}")
extra = " (+ up to 2 keyword hits)" if args.mode == "hybrid" else ""
print(f"hit@{args.k}{extra}: {hits}/{total} = {hits / total:.0%}\n")

print(f"== off-topic refusal (best score < {MIN_SCORE}) ==")
refused = n_off = 0
for r in rows:
    if r["route"] != "off_topic":
        continue
    n_off += 1
    best = search(r["question"], k=1, mode=args.mode)[0]["score"]
    refused += best < MIN_SCORE
    print(f"{'OK  ' if best < MIN_SCORE else 'MISS'} {r['question']:45s} best={best}")
print(f"refused: {refused}/{n_off}\n")

# also check we don't refuse real course questions
low = [r["question"] for r in rows if r["route"] == "qa" and search(r["question"], k=1, mode=args.mode)[0]["score"] < MIN_SCORE]
print(f"course questions wrongly below threshold: {len(low)} {low}\n")

# ---------- part 2: routing ----------
if args.no_llm or not os.getenv("OPENAI_API_KEY"):
    print("no OPENAI_API_KEY, skipping routing eval")
    sys.exit()

print("== routing ==")
correct = 0
start = time.time()
for r in rows:
    got = classify({"question": r["question"]})["route"]
    correct += got == r["route"]
    print(f"{'OK  ' if got == r['route'] else 'MISS'} {r['question'][:55]:55s} expected={r['route']:9s} got={got}")
print(f"routing accuracy: {correct}/{len(rows)} = {correct / len(rows):.0%}")
print(f"avg classify latency: {(time.time() - start) / len(rows):.2f}s")
