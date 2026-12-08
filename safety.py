"""prompt injection check for uploaded slides: regex -> cheap llm screen -> gpt-4.1 double check
(just telling the model to ignore it in the prompt didn't work, see eval/rai_eval.py)"""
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
    from graph import call  # import here, avoids loading graph when there's no key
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
    reasons = {i: "regex" for i, t in enumerate(texts) if regex_flag(t)}
    if not use_llm:
        return reasons
    for i in llm_flag(texts):
        reasons.setdefault(i, "llm")
    # double check everything that got flagged
    return {i: why for i, why in reasons.items() if llm_confirm(texts[i])}
