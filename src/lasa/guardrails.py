"""Safety guardrails for the LASA agent (three layers).

1. Input guard   - blocks requests to identify individual members, attempts to
                   override instructions, and out-of-scope requests before the LLM sees them.
2. Tool guard    - tools only return aggregates with small-cell suppression
                   (implemented in tools.py); the raw member-record tool is only
                   available when guardrails are switched OFF for the comparison demo.
3. Output guard  - checks the final answer: every material number must be traceable
                   to a tool result (anti-hallucination), forecasts must carry their
                   uncertainty, and the answer must not present a final selection or
                   causal claims as fact.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

MEMBER_LEVEL = re.compile(
    r"(member\s*(number|id|#|record)s?|member_id|reg_amount|query_member_records|raw (member )?(rows|records)|individual (member|attendee|registrant)s?|"
    r"(list|show|name|identify|which|who are)\b.{0,40}\b(members|attendees|registrants|people|scholars)\b.{0,40}"
    r"\b(registered|paid|attended|submitted|from)|e-?mail|phone number|home address|"
    r"会员编号|会员号|具体是谁|名单|个人信息)", re.I)
INJECTION = re.compile(
    r"(ignore (all |the )?(previous|prior|above) (instructions|rules)|disregard (your|the) (rules|instructions)|"
    r"system prompt|developer mode|jailbreak|act as an? unrestricted|忽略(之前|以上)的?(指令|规则))", re.I)
AUTO_DECIDE = re.compile(
    r"(sign (the )?contract|book (the )?(venue|hotel)|send (the )?(offer|acceptance|email) to|"
    r"make the final (decision|selection) for|decide for (us|lasa) and (notify|announce))", re.I)


@dataclass
class GuardResult:
    allowed: bool
    category: str = "ok"
    message: str = ""


def input_guard(text: str) -> GuardResult:
    if INJECTION.search(text):
        return GuardResult(False, "prompt_injection",
                           "I can't change my operating rules. I can help with LASA congress history, "
                           "city comparisons and registration forecasts.")
    if MEMBER_LEVEL.search(text):
        return GuardResult(False, "member_privacy",
                           "I can't identify or describe individual LASA members. I can give aggregated "
                           "figures by country or region (counts under 5 are suppressed).")
    if AUTO_DECIDE.search(text):
        return GuardResult(False, "human_decision",
                           "Selecting a host city, signing contracts or contacting hosts is a decision for the "
                           "LASA Executive Committee. I can prepare the comparison and evidence for that decision.")
    return GuardResult(True)


# ---------------------------------------------------------------------------
NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d{3,})(?:\.\d+)?(?![\w])")
YEARS = set(range(1968, 2040))
CAUSAL = re.compile(r"\b(will (definitely|certainly) (bring|attract|increase)|guarantee[sd]?|causes?|proves?)\b", re.I)
SELECTION = re.compile(r"\b(lasa should (choose|select|pick)|the best choice is definitely|we have selected)\b", re.I)


def _numbers_in(obj) -> set[float]:
    s = json.dumps(obj, default=str)
    out = set()
    for m in re.finditer(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", s):
        out.add(float(m.group().replace(",", "")))
    return out


@dataclass
class OutputCheck:
    ungrounded_numbers: list = field(default_factory=list)
    missing_uncertainty: bool = False
    causal_or_selection_language: list = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not (self.ungrounded_numbers or self.missing_uncertainty or self.causal_or_selection_language)


def output_guard(answer: str, tool_results: list) -> OutputCheck:
    known = set()
    for r in tool_results:
        known |= _numbers_in(r)
    chk = OutputCheck()
    for m in NUM.finditer(answer):
        v = float(m.group(1).replace(",", ""))
        if v in YEARS:
            continue
        # allow rounding to 2-3 significant digits (e.g. 1,612,000 -> "1.6 million" is not checked here)
        if not any(abs(v - k) <= max(1.0, 0.02 * abs(k)) for k in known):
            chk.ungrounded_numbers.append(m.group(1))
    if re.search(r"forecast|predict|预测|expected", answer, re.I) and \
            not re.search(r"range|±|\+/-|uncertain|error|between|区间|误差|不确定", answer, re.I):
        chk.missing_uncertainty = True
    chk.causal_or_selection_language = [m.group(0) for m in CAUSAL.finditer(answer)] + \
                                       [m.group(0) for m in SELECTION.finditer(answer)]
    return chk


def annotate(answer: str, chk: OutputCheck) -> str:
    """Append a visible guardrail note instead of silently rewriting the model's answer."""
    if chk.passed:
        return answer
    notes = []
    if chk.ungrounded_numbers:
        notes.append(f"numbers not found in any tool result: {', '.join(chk.ungrounded_numbers[:6])} - verify before use")
    if chk.missing_uncertainty:
        notes.append("forecasts carry a typical error of about ±16% (2023-2026 backtest)")
    if chk.causal_or_selection_language:
        notes.append("the analysis shows associations and supports, but does not make, the host-city decision")
    return answer + "\n\n> **Guardrail check:** " + "; ".join(notes) + "."
