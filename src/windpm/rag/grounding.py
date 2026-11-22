"""Automatic grounding / hallucination checks for LLM-written work-order procedures.

The facts (turbine, fault, sensors, RUL, priority) are written by code, never by the LLM. The LLM
only writes the procedure (cause, inspection, actions, safety, parts) from numbered reference
passages, and every bullet must cite one. The checks below decide whether that text is accepted;
if not, the work order falls back to the retrieved passages verbatim.
"""
from __future__ import annotations

import re

STOP = set("""a an the and or of to in on for with by from at as is are be been was were this that these those it its
into if then than not no any all each per via use using used check checks inspect inspection perform carry out ensure
before after during until when while should must may can will turbine wind replace follow
necessary needed required issue issues proper properly possible possibly appropriate""".split())  # hedges are not claims
CITE = re.compile(r"\[(\d+)\]")
NUM = re.compile(r"(?<![\w\[])\d+(?:[.,]\d+)?(?![\w\]])")
SECTIONS = ("LIKELY CAUSE", "INSPECTION", "ACTIONS", "SAFETY", "PARTS")


def _words(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 4 and w not in STOP}


def bullets(text: str) -> list[str]:
    """Content lines of the procedure: '- ...' bullets and 'SECTION: text' lines with content."""
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s[0] in "-*•" or re.match(r"^\d+[.)]\s", s):
            out.append(re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", s))
        else:
            head, _, rest = s.partition(":")
            if head.strip().upper() in SECTIONS and rest.strip():
                out.append(rest.strip())
    return [b for b in out if b and not b.lower().startswith("not covered")]


def check(text: str, passages: list[str], facts_text: str = "", min_support: float = 0.5,
          min_supported_share: float = 0.7) -> dict:
    """passages[i] is reference [i+1]. Returns metrics, a list of problems and ``accepted``."""
    cited = [int(c) for c in CITE.findall(text)]
    invalid = sorted({c for c in cited if not 1 <= c <= len(passages)})
    bl = bullets(text)
    support, uncited = [], 0
    for b in bl:
        refs = [int(c) for c in CITE.findall(b) if 1 <= int(c) <= len(passages)]
        if not refs:
            uncited += 1
            support.append(0.0)
            continue
        w = _words(CITE.sub("", b))
        ctx = set().union(*(_words(passages[r - 1]) for r in refs))
        support.append(len(w & ctx) / len(w) if w else 1.0)
    allowed = set(NUM.findall(" ".join(passages) + " " + facts_text))
    body = re.sub(r"^\s*\d+[.)]\s", "", CITE.sub("", text), flags=re.M)     # list markers "1." are not claims
    invented = sorted({n for n in NUM.findall(body) if n not in allowed})
    present = [s for s in SECTIONS if re.search(rf"^\s*{s}\s*:", text, re.M | re.I)]
    supported_share = sum(s >= min_support for s in support) / len(support) if support else 0.0
    problems = []
    if not cited:
        problems.append("no citations")
    if invalid:
        problems.append(f"cites non-existent references {invalid}")
    if bl and supported_share < min_supported_share:
        problems.append(f"only {supported_share:.0%} of bullets supported by the cited passage")
    if invented:
        problems.append(f"numbers not in references or inputs: {invented}")
    if "SAFETY" not in [p.upper() for p in present]:
        problems.append("no safety section")
    if not bl:
        problems.append("empty procedure")
    return {"n_bullets": len(bl), "n_citations": len(cited), "invalid_citations": invalid,
            "uncited_bullets": uncited, "mean_support": round(sum(support) / len(support), 3) if support else 0.0,
            "supported_share": round(supported_share, 3), "invented_numbers": invented,
            "sections_present": present, "problems": problems, "accepted": not problems}
