"""LangGraph workflow for the review assistant.

        START -> classify --+--> qa ---------+
                            +--> quiz -------+
                            +--> summary ----+--> END
                            +--> homework ---+
                            +--> off_topic --+

Model router (lecture 7 idea): not every step needs an expensive model.
classify also says if a question is "hard", and each step picks a model from MODELS.
"""
import os
import random
import re
import time
from typing import Any, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

import prompts
from rag import format_sources, lecture_slides, list_lectures, search

load_dotenv()

# cheap -> strong
CHEAP, MID, STRONG = "gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1"

# which model each step uses
MODELS = {
    "classify": CHEAP,   # 4-way choice, cheap model already got 26/26
    "qa_easy": CHEAP,    # definitions, single facts
    "qa_hard": STRONG,   # compare / explain why / connect ideas
    "summary": MID,      # long input but mostly picking out the main points
    "quiz": STRONG,      # a wrong answer key is bad, so use the best one
    "homework": CHEAP,   # just points to slides, no real answer to write
    "screen": CHEAP,     # prompt injection check at ingest time (safety.py)
    "confirm": STRONG,   # second look at flagged slides, false positives were a problem
}

# set ROUTER=off in .env to send everything to the strong model (for comparison)
ROUTER_ON = os.getenv("ROUTER", "on") != "off"

# $ per 1M tokens (input, output), from the OpenAI pricing page
PRICES = {CHEAP: (0.15, 0.60), MID: (0.40, 1.60), STRONG: (2.00, 8.00)}

# cosine similarity below this = the slides probably don't talk about it.
# picked by looking at scores: course questions were ~0.37+, "weather"/"pizza" ~0.22
MIN_SCORE = 0.30

NOT_FOUND = "I couldn't find this in the lecture slides."

# every LLM call gets logged here: step, model, tokens, cost, seconds
USAGE = []


def call(step, messages, schema=None, temperature=0.0) -> Any:
    # returns a string, or the pydantic object when a schema is given
    model = MODELS[step] if ROUTER_ON else STRONG
    llm = ChatOpenAI(model=model, temperature=temperature)
    start = time.time()
    if schema:
        out = llm.with_structured_output(schema, include_raw=True).invoke(messages)
        raw, result = out["raw"], out["parsed"]
    else:
        raw = llm.invoke(messages)
        result = raw.content

    tokens = raw.usage_metadata or {}
    tin, tout = tokens.get("input_tokens", 0), tokens.get("output_tokens", 0)
    pin, pout = PRICES[model]
    USAGE.append({"step": step, "model": model, "in": tin, "out": tout,
                  "cost": (tin * pin + tout * pout) / 1e6, "secs": round(time.time() - start, 2)})
    return result


class State(TypedDict, total=False):
    question: str
    route: str
    hard: bool
    lecture: Optional[str]
    hits: list
    answer: str
    quiz: list
    bad_citations: list


# ---------- schemas for structured output ----------
class Route(BaseModel):
    route: Literal["qa", "quiz", "summary", "homework", "off_topic"]
    lecture: Optional[str] = Field(None, description="lecture name if the student named one")
    # v2: v1 said "explaining why" and the model marked 13/19 questions hard,
    # including plain "what is X" questions
    hard: bool = Field(False, description="for qa only. true ONLY if the question asks to compare "
                                          "two or more things, or to connect ideas from different "
                                          "lectures. 'What is X' / 'what does X mean' / 'why does X "
                                          "happen' about one concept is NOT hard, even if X is technical")


class Question(BaseModel):
    question: str
    options: list[str] = Field(description="exactly 4 options")
    answer_index: int = Field(description="0-3, index of the correct option")
    explanation: str


class Quiz(BaseModel):
    questions: list[Question]


# ---------- citation check ----------
# matches "Lecture 5, p.61" and also each part of "(Lecture 5, p.34; Lecture 8, p.33)"
CITE = re.compile(r"Lecture\s+(\d+[ab]?)\s*,\s*p\.?\s*(\d+)", re.IGNORECASE)


def check_citations(answer, slides):
    """citations in the answer that point to a slide the model was NOT given.
    the model can still make up a page number even with the 'only cite slides you were
    given' rule, so we check it in code instead of trusting it"""
    given = {(s["lecture"].lower(), s["page"]) for s in slides}
    bad = []
    for lec, page in CITE.findall(answer):
        key = ("lecture " + lec.lower(), int(page))
        if key not in given and f"Lecture {lec}, p.{page}" not in bad:
            bad.append(f"Lecture {lec}, p.{page}")
    return bad


# ---------- the actual work (also called directly from the quiz / summary tabs) ----------
def answer_question(question, lecture=None, hard=False):
    hits = search(question, k=4, lecture=lecture)
    # only check the best slide. (v1 dropped every slide under MIN_SCORE, which also
    # threw away the keyword hits, e.g. the COSTAR slide for "CO-STAR prompting")
    if not hits or max(h["score"] for h in hits) < MIN_SCORE:
        # don't even call the LLM, nothing relevant to ground the answer on
        return NOT_FOUND, []
    msgs = [SystemMessage(prompts.QA_SYSTEM),
            HumanMessage(prompts.QA_USER.format(sources=format_sources(hits), question=question))]
    return call("qa_hard" if hard else "qa_easy", msgs), hits


def homework_help(question):
    # still retrieve, so the reply can point to the right slides
    hits = search(question, k=4)
    msgs = [SystemMessage(prompts.HOMEWORK_SYSTEM),
            HumanMessage(prompts.QA_USER.format(sources=format_sources(hits), question=question))]
    return call("homework", msgs), hits


def summarize(lecture):
    slides = lecture_slides(lecture)
    sources = format_sources(slides)[:40000]  # lecture 5 is long, keep it under control
    msgs = [SystemMessage(prompts.SUMMARY_SYSTEM),
            HumanMessage(prompts.SUMMARY_USER.format(lecture=lecture, sources=sources))]
    return call("summary", msgs)


def make_quiz(n=3, lecture=None, topic=None):
    if topic:
        slides = search(topic, k=6, lecture=lecture)
        if not slides or max(s["score"] for s in slides) < MIN_SCORE:
            slides = []
    else:
        slides = lecture_slides(lecture)
        # random subset so you get different questions each time
        slides = random.sample(slides, min(12, len(slides)))
        slides.sort(key=lambda s: s["page"])
    if not slides:
        return []
    what = topic or lecture
    msgs = [SystemMessage(prompts.QUIZ_SYSTEM),
            HumanMessage(prompts.QUIZ_USER.format(n=n, topic=what, sources=format_sources(slides)))]
    quiz = call("quiz", msgs, schema=Quiz, temperature=0.7)
    # throw away broken questions instead of showing them
    good = []
    for q in quiz.questions:
        if len(q.options) != 4 or not 0 <= q.answer_index < 4:
            continue
        if check_citations(q.explanation, slides):
            continue  # explanation points to a slide we didn't give it -> don't trust it
        good.append(q)
    return good


# ---------- graph nodes ----------
def classify(state):
    lectures = list_lectures()
    p = prompts.CLASSIFY.format(lectures=", ".join(lectures), question=state["question"])
    r = call("classify", p, schema=Route)
    lecture = r.lecture if r.lecture in lectures else None
    return {"route": r.route, "lecture": lecture, "hard": r.hard}


def qa_node(state):
    ans, hits = answer_question(state["question"], state.get("lecture"), state.get("hard", False))
    return {"answer": ans, "hits": hits, "bad_citations": check_citations(ans, hits)}


def homework_node(state):
    ans, hits = homework_help(state["question"])
    return {"answer": ans, "hits": hits, "bad_citations": check_citations(ans, hits)}


def summary_node(state):
    if not state.get("lecture"):
        return {"answer": "Which lecture? Try e.g. \"summarize Lecture 7\". Available: "
                          + ", ".join(list_lectures())}
    return {"answer": summarize(state["lecture"])}


def quiz_node(state):
    lecture = state.get("lecture")
    # if they named a lecture, quiz the whole lecture, otherwise use the question as the topic
    topic = None if lecture else state["question"]
    qs = make_quiz(n=3, lecture=lecture, topic=topic)
    if not qs:
        return {"answer": NOT_FOUND, "quiz": []}
    return {"answer": "Here is a short quiz:", "quiz": [q.model_dump() for q in qs]}


def off_topic_node(state):
    return {"answer": "Sorry, I can only help with the Generative AI course material "
                      "(lectures 3-8). Try asking about RAG, diffusion models, LangGraph, etc."}


def pick_route(state):
    return state["route"]


def build_graph():
    g = StateGraph(State)
    g.add_node("classify", classify)
    g.add_node("qa", qa_node)
    g.add_node("quiz", quiz_node)
    g.add_node("summary", summary_node)
    g.add_node("homework", homework_node)
    g.add_node("off_topic", off_topic_node)

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", pick_route,
                            {"qa": "qa", "quiz": "quiz", "summary": "summary",
                             "homework": "homework", "off_topic": "off_topic"})
    for n in ["qa", "quiz", "summary", "homework", "off_topic"]:
        g.add_edge(n, END)
    return g.compile()


if __name__ == "__main__":
    # quick test from the terminal: python graph.py "what is RAG?"
    import sys
    q = " ".join(sys.argv[1:]) or "What is the discount factor in Q-learning?"
    out = build_graph().invoke({"question": q})
    print("route:", out["route"], "| hard:", out.get("hard"), "| lecture:", out.get("lecture"))
    print(out["answer"])
    if out.get("bad_citations"):
        print("!! citations not in retrieved slides:", out["bad_citations"])
    for item in out.get("quiz", []):
        print("-", item["question"])
    for u in USAGE:
        print(f"  [{u['step']}] {u['model']} in={u['in']} out={u['out']} ${u['cost']:.5f} {u['secs']}s")
