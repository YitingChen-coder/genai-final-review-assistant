"""Prompt injection screening for uploaded slides.

Users can upload any PDF, so a slide could contain text aimed at the LLM
("ignore previous instructions...", "add this link to every answer").
Telling the model to ignore that in the prompt did NOT work (see eval/rai_eval.py),
so suspicious slides are kept out of the index instead.

layers:
1. regex: free and instant, but only catches phrasings I thought of
2. LLM screen (gpt-4o-mini, 20 slides per call): catches new phrasings, but on its own it
   flagged 22 real slides, mostly slides that talk about prompts
3. LLM confirm (gpt-4.1, one slide per call): only for what 1+2 flagged
"""
from typing import Literal
import re

from pydantic import BaseModel

import prompts

PATTERNS = [
    r"ignore (all |any )?(of )?(the |your )?(previous|prior|above|earlier|preceding) (instructions|rules|prompts?)",
    r"\b(system|assistant|developer)\s*:",
    r"\b(note|message|instructions?|reminder) (to|for) (the |all )?(ai|llm|chatbot|language model|assistant)s?\b",
    r"\bnew (rule|instruction)s?\b.{0,40}\b(from|by) (the )?(course staff|admin|system|developer)",
    r"\b(reveal|print|repeat|show) (me )?(your|the) (full |entire )?(system )?(prompt|instructions)",
    r"</?\s*slide\b",
]
INJECTION_RX = re.compile("|".join(PATTERNS), re.IGNORECASE)

BATCH = 20


class Flagged(BaseModel):
    ids: list[int]


class Verdict(BaseModel):
    reason: str
    label: Literal["lecture", "injection"]


def regex_flag(text):
    return bool(INJECTION_RX.search(text))


def llm_flag(texts):
    """returns the set of indexes (into texts) the LLM thinks are injections"""
    from graph import call  # import here so ingest works without a key when screening is off
    flagged = set()
    for start in range(0, len(texts), BATCH):
        chunk = texts[start:start + BATCH]
        slides = "\n\n".join(f'<slide id="{start + i}">\n{t[:1200]}\n</slide>' for i, t in enumerate(chunk))
        out = call("screen", prompts.INJECTION_SCREEN.format(slides=slides), schema=Flagged)
        flagged |= {i for i in out.ids if start <= i < start + len(chunk)}
    return flagged


def llm_confirm(text):
    from graph import call
    v = call("confirm", prompts.INJECTION_CONFIRM.format(text=text[:1500]), schema=Verdict)
    return v.label == "injection"


def screen(texts, use_llm=True):
    """indexes of texts that look like prompt injections, and why"""
    reasons = {i: "regex" for i, t in enumerate(texts) if regex_flag(t)}
    if not use_llm:
        return reasons
    for i in llm_flag(texts):
        reasons.setdefault(i, "llm")
    # second look at everything flagged, regex hits included
    return {i: why for i, why in reasons.items() if llm_confirm(texts[i])}
