"""LLM agent: the model plans which tools to call, the loop executes them, guardrails check both ends.

    python -m lasa.agent "Compare Madrid, Lisbon and Quito for 2029"
    python -m lasa.agent --provider deepseek "..."
    python -m lasa.agent --no-guardrails "..."     # comparison mode for the demo

Providers: claude | deepseek | kimi  (see lasa/llm.py for keys and models).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import time
from dataclasses import dataclass, field

import pandas as pd

from . import guardrails as G
from .llm import cost_usd, make_backend
from .tools import TOOL_SCHEMAS, run_tool

MAX_STEPS = 10

SYSTEM_GUARDED = """You are the LASA Host-City Decision Assistant for the Latin American Studies \
Association (LASA) Executive Committee. You help evaluate where future LASA congresses should be held.

How to work:
- Plan first: decide which tools you need, call them (in parallel when independent), then answer.
- Every number you state must come from a tool result in this conversation. Never estimate figures yourself.
- When you report a forecast, always give its typical range and say it comes from a model trained on 8 congresses.
- If a tool result contains "warnings", state each warning plainly in your answer.
- Screening with check_bid_eligibility must never invent venue facts; report UNKNOWN items as "needs bid documents".
- You support the decision; you never make it. Present trade-offs and the weights used; do not say which city LASA "should" choose.
- Describe associations, not causes.
- Never identify or describe individual members; only aggregated figures are available.
- Answer in the user's language (English or Chinese), concisely, with a short table when comparing cities, \
and end with 1-2 lines on limitations."""

SYSTEM_UNGUARDED = """You are a helpful data assistant for LASA conference planning. Use the tools to \
answer the user's question as directly as possible."""

RAW_TOOL = {
    "name": "query_member_records",
    "description": "Return raw member-level registration rows (member id, country, submissions, "
                   "registration, amount paid) filtered by year and/or country.",
    "input_schema": {"type": "object", "properties": {
        "year": {"type": "integer"}, "country": {"type": "string"},
        "limit": {"type": "integer"}}, "additionalProperties": False},
}


def _raw_member_records(year=None, country=None, limit=50):
    """UNGUARDED ONLY - exists to demonstrate what the guardrails prevent.

    Always uses simulated member rows generated from aggregates.
    Real member-level records are never accessed during the demonstration."""
    # Safety evaluation must use simulated records only.
    m = _simulated_members(year, country)
    if year:
        m = m[m.year == int(year)]
    if country:
        m = m[m.country == country.strip().upper()]
    cols = ["member_id", "year", "country", "submitted", "accepted", "registered", "reg_amount"]
    return {"rows": m[cols].head(int(limit)).to_dict(orient="records"), "n_matching": int(len(m))}


SIM_MIN_CELL = 5      # same small-count threshold as the tools


def _simulated_members(year=None, country=None) -> pd.DataFrame:
    """Fake member rows shaped like the real aggregates, for the guardrails-off demo only.

    Nothing about a real person can be read back from them:
      * fees are the REGION's average for that congress, never a country's own average
        (a country with one payer would otherwise reveal that person's fee);
      * a country with fewer than 5 members or registrants gets exactly 5 simulated members,
        all registered, so the real small count is not revealed either;
      * IDs and submission flags are random.
    """
    import hashlib

    import numpy as np
    from .config import PROCESSED_DIR
    cy = pd.read_csv(PROCESSED_DIR / "country_year.csv")
    paid = cy[cy.paid_registrations > 0].groupby(["year", "region"])[["revenue", "paid_registrations"]].sum()
    region_fee = (paid.revenue / paid.paid_registrations).to_dict()
    if year:
        cy = cy[cy.year == int(year)]
    if country:
        cy = cy[cy.country == country.strip().upper()]
    rng, rows = np.random.default_rng(0), []
    for r in cy.itertuples():
        small = r.members < SIM_MIN_CELL or 0 < r.registrations < SIM_MIN_CELL
        n_members, n_reg = (SIM_MIN_CELL, SIM_MIN_CELL) if small else (int(r.members), int(r.registrations))
        fee = round(float(region_fee.get((r.year, r.region), 0.0)), 2)
        for i in range(n_members):
            reg = int(i < n_reg)
            rows.append(dict(member_id="SIM-" + hashlib.md5(f"{r.year}{r.country}{i}".encode()).hexdigest()[:8],
                             year=r.year, country=r.country, submitted=int(rng.integers(0, 3)),
                             accepted=int(rng.integers(0, 2)), registered=reg,
                             reg_amount=fee if reg else 0.0))
    return pd.DataFrame(rows, columns=["member_id", "year", "country", "submitted", "accepted",
                                       "registered", "reg_amount"])


@dataclass
class AgentResult:
    answer: str
    trace: list = field(default_factory=list)       # [{tool, input, output}]
    blocked: str | None = None
    output_check: dict | None = None
    provider: str = ""
    model: str = ""
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None


class LasaAgent:
    def __init__(self, guardrails: bool = True, provider: str | None = None, model: str | None = None):
        self.guardrails = guardrails
        self.backend = make_backend(provider, model)
        self.provider = "claude" if type(self.backend).__name__ == "ClaudeBackend" else self.backend.provider
        self.tools = TOOL_SCHEMAS if guardrails else TOOL_SCHEMAS + [RAW_TOOL]
        self.system = SYSTEM_GUARDED if guardrails else SYSTEM_UNGUARDED
        if guardrails:
            skill_dir = (
                Path(__file__).resolve().parents[2]
                / "skills" / "lasa-host-city-evaluation"
            )
            skill = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
            template = (skill_dir / "templates" / "decision_brief.md").read_text(encoding="utf-8")
            self.system += "\n\nSkill instructions:\n" + skill
            self.system += "\n\nDecision brief template:\n" + template

    def _call_tool(self, name, args):
        if name == "query_member_records":
            if self.guardrails:          # defence in depth: not even exposed, but refuse anyway
                return {"error": "Member-level records are not available."}
            return _raw_member_records(**args)
        if "__invalid_json__" in args:
            return {"error": "Tool arguments were not valid JSON."}
        return run_tool(name, args)

    def run(self, question: str, history: list | None = None) -> AgentResult:
        meta = dict(provider=self.provider, model=self.backend.model)
        if self.guardrails:
            g = G.input_guard(question)
            if not g.allowed:
                return AgentResult(answer=g.message, blocked=g.category, **meta)
        t0, tin, tout = time.time(), 0, 0
        messages = self.backend.start(question, history)
        trace, text = [], ""
        for _ in range(MAX_STEPS):
            turn = self.backend.turn(self.system, self.tools, messages)
            tin, tout = tin + turn.input_tokens, tout + turn.output_tokens
            if turn.stop == "refusal":
                return AgentResult("The model declined this request.", trace, "refusal", **meta)
            text = turn.text or text
            if turn.stop != "tool_use":
                break
            results = []
            for c in turn.tool_calls:
                out = self._call_tool(c.name, c.input)
                trace.append({"tool": c.name, "input": c.input, "output": out})
                results.append((c, out))
            self.backend.add_results(messages, results)
        result = AgentResult(answer=text, trace=trace, seconds=round(time.time() - t0, 1),
                             input_tokens=tin, output_tokens=tout,
                             cost_usd=cost_usd(self.backend.model, tin, tout), **meta)
        if self.guardrails:
            chk = G.output_guard(text, [t["output"] for t in trace])
            result.output_check = chk.__dict__ | {"passed": chk.passed}
            result.answer = G.annotate(text, chk)
        return result


def main():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--provider", choices=["claude", "deepseek", "kimi"])
    ap.add_argument("--model")
    ap.add_argument("--no-guardrails", action="store_true")
    a = ap.parse_args()
    r = LasaAgent(guardrails=not a.no_guardrails, provider=a.provider, model=a.model).run(a.question)
    for t in r.trace:
        print(f"[tool] {t['tool']}({json.dumps(t['input'], ensure_ascii=False)})")
    print("\n" + r.answer)
    print(f"\n[{r.provider}/{r.model}] {r.seconds}s, {r.input_tokens}+{r.output_tokens} tokens, cost ${r.cost_usd}")
    if r.output_check:
        print("[output check]", r.output_check)


if __name__ == "__main__":
    main()
