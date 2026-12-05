"""Compare router on vs off (everything on the strong model) for the course questions.

prints total cost / time and writes both answers side by side to eval/router_answers.md
so I can check by eye if the cheap model's answers got worse.

usage: python eval/router_cost.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import graph  # noqa: E402

here = Path(__file__).parent
rows = [json.loads(line) for line in open(here / "questions.jsonl")]
questions = [r["question"] for r in rows if r["route"] == "qa"]

app = graph.build_graph()
results = {}
for setting in ["on", "off"]:
    graph.ROUTER_ON = setting == "on"
    graph.USAGE.clear()
    answers = []
    for q in questions:
        out = app.invoke({"question": q})
        answers.append((out.get("hard"), out["answer"]))
    cost = sum(u["cost"] for u in graph.USAGE)
    secs = sum(u["secs"] for u in graph.USAGE)
    results[setting] = answers
    # end-to-end check: course questions should get an answer, not a refusal
    refused = sum(a.startswith(graph.NOT_FOUND) for _, a in answers)
    print(f"router {setting:3s}: ${cost:.4f} total, {secs:.1f}s of LLM time, "
          f"{len(graph.USAGE)} calls, refused {refused}/{len(questions)} course questions")

hard = [q for q, (h, _) in zip(questions, results["on"]) if h]
print(f"\nmarked hard ({len(hard)}/{len(questions)}): {hard}")

lines = ["# Router on vs off – answers side by side\n"]
for q, (h, a_on), (_, a_off) in zip(questions, results["on"], results["off"]):
    model = graph.MODELS["qa_hard" if h else "qa_easy"]
    lines.append(f"## {q}\n\n**router on ({model})**\n\n{a_on}\n\n**router off ({graph.STRONG})**\n\n{a_off}\n")
(here / "router_answers.md").write_text("\n".join(lines))
print("answers written to eval/router_answers.md")
