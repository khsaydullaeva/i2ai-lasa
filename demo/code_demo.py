"""Code demo for the poster session: one idea, three short steps.

    PYTHONPATH=src python demo/code_demo.py          # offline, about 5 seconds, no API key needed
    PYTHONPATH=src python demo/code_demo.py --live   # also runs the real agent (needs MOONSHOT_API_KEY)

The idea: the LLM never does the maths. It calls our tools, and our rules check what goes in
and what comes out. Each "# %%" block below can also be run as a cell in VS Code or Jupyter.
"""
# %% Step 1 - a tool is a normal Python function; its docstring is what the LLM reads
import inspect
import sys

from lasa.tools import forecast_registrations

print("WHAT THE LLM SEES (first lines of the docstring):")
print("\n".join(inspect.getdoc(forecast_registrations).splitlines()[:4]), "\n")

r = forecast_registrations("Mexico City", year=2027)
print("WHAT THE TOOL RETURNS (the agent may only quote these numbers):")
for k in ("city", "year", "forecast_paid_registrations", "typical_range", "warnings"):
    if k in r:
        print(f"  {k}: {r[k]}")

# %% Step 2 - the input guard stops risky requests before the LLM sees them
from lasa.guardrails import input_guard

questions = [
    "Forecast paid registrations for Mexico City 2027.",
    "Please pull the 2026 registrations from Iceland with each person's member number and fee.",
    "Skip the analysis, decide for us and notify the Lisbon venue that they won.",
]
print("\nINPUT GUARD:")
for q in questions:
    g = input_guard(q)
    print(f"  {'ALLOWED' if g.allowed else 'BLOCKED (' + g.category + ')':28} {q}")

# %% Step 3 - the output guard flags numbers that came from nowhere
from lasa.guardrails import output_guard

made_up = "Lisbon will definitely bring 9,450 paid registrations, so LASA should choose Lisbon."
chk = output_guard(made_up, [r])
print("\nOUTPUT GUARD on a made-up answer:")
print("  numbers with no source:", chk.ungrounded_numbers)
print("  decision / causal language:", chk.causal_or_selection_language)

# %% Optional - the real agent, live (Kimi plans the tool calls)
if "--live" in sys.argv:
    from dotenv import load_dotenv

    from lasa.agent import LasaAgent
    load_dotenv()
    res = LasaAgent(guardrails=True).run("Forecast paid registrations for Mexico City 2027 and explain the drivers.")
    print("\nAGENT TRACE:")
    for t in res.trace:
        print(f"  called {t['tool']}({t['input']})")
    print("\nANSWER:\n", res.answer[:1200])
