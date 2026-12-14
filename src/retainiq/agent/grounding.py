"""Check the rule "every number in an answer must come from a tool result".

A number in the answer is *grounded* when it matches a number in the tool results or the
question, allowing for rounding (to the decimals shown, or within 0.5%) and for proportions
written as percentages. Customer IDs and small integers (<= 24: list numbering, "12-month",
"3 months") are ignored, so the check flags invented amounts, rates and counts.
"""

from __future__ import annotations

import json
import re
from typing import Any

ID_PATTERN = re.compile(r"\b\d{4}-[A-Z]{5}\b")
NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)")
SMALL_INT = 24
HYPHENS = re.compile(r"[\u2010-\u2014\u2212]")
# Digit groups separated by a space or thin/no-break space: "3 281.16" -> "3281.16".
SPACED_THOUSANDS = re.compile(r"(?<=\d)[ \u00a0\u2009\u202f](?=\d{3}(?!\d))")


def normalise(text: str) -> str:
    """Unify hyphen variants and remove spaces used as thousands separators."""
    return SPACED_THOUSANDS.sub("", HYPHENS.sub("-", text))


def _numbers(text: str) -> list[tuple[float, int]]:
    """(value, decimals shown) for each number in ``text``."""
    out: list[tuple[float, int]] = []
    for raw in NUMBER.findall(ID_PATTERN.sub(" ", normalise(text))):
        s = raw.replace(",", "")
        try:
            out.append((float(s), len(s.split(".")[1]) if "." in s else 0))
        except ValueError:
            continue
    return out


def _matches(value: float, decimals: int, ref: float) -> bool:
    for r in (ref, ref * 100):
        if round(r, decimals) == value or abs(r - value) <= 0.005 * max(abs(r), 1e-9):
            return True
    return False


def ungrounded_numbers(answer: str, question: str, trace: list[dict[str, Any]]) -> list[str]:
    """Numbers in ``answer`` that no tool result (or the question) supports."""
    refs = [v for v, _ in _numbers(question)]
    refs += [v for v, _ in _numbers(json.dumps([t.get("result") for t in trace], default=str))]
    bad: list[str] = []
    for value, decimals in _numbers(answer):
        if decimals == 0 and value <= SMALL_INT:
            continue
        if not any(_matches(value, decimals, r) for r in refs):
            bad.append(f"{value:g}" if decimals == 0 else f"{value:.{decimals}f}")
    return bad
