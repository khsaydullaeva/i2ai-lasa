# Where should the conference meet? An AI host-city assistant for LASA

**Intro to AI · Carnegie Mellon University, Heinz College · Fall 2026 · Group 8**

A decision-support tool built for the **Latin American Studies Association (LASA)**, an academic association
of over 13,000 members that holds one international conference a year. It answers the question the
Executive Committee faces each time it picks a host city:

> *If the conference is held in city X, roughly how many members will pay to attend, and why?*

The tool combines a forecasting model trained on ten conferences (2017–2026), team-researched travel data
(visas, airfare, hotel costs) and an LLM agent that uses our own tools to answer questions in plain
language, behind privacy and safety guardrails.

> **About this repository.** This is a public portfolio copy of a team project that was developed in a
> private repository and deployed privately for the client. **No LASA data is included:** no member
> records, no aggregated files, no figures computed from them, no Bid Book content and no internal
> planning information.
> - **Screenshots** show the app running on **synthetic data**. Every number in them is made up.
> - **Statistics** in this README and in the [data exploration](notebooks/data_exploration.ipynb) come from
>   LASA's own public reports, with sources. Findings from the private data are described in words only.
> - **Bid Book thresholds** in the code are illustrative placeholders.
>
> This is a student pilot, not an official LASA product.

![Landing page of the app (synthetic data)](docs/img/01_landing.jpg)

---

## What we delivered to LASA

| Deliverable | What it gives the committee |
|---|---|
| **Web app** (Streamlit, 5 tabs) deployed for the client | Forecast for any candidate city and year, past-conference analytics, side-by-side city comparison, a chat assistant, and a page that explains the model's accuracy |
| **Attendance forecasting model** | Paid registrations per city with an honest range, split by member region and country, with the drivers behind each number |
| **AI agent with 7 custom tools** | Plain-language questions ("Compare Madrid, Lisbon and Quito for 2029") answered from tool results only, with a visible trace of every step |
| **Bid Book screening** | Each city checked against LASA's hosting rules: PASS / FAIL, or UNKNOWN when only the bid documents can answer |
| **Privacy and safety layer** | Member data aggregated and pseudonymised; three-layer guardrails, tested with and without (red-team and everyday prompts) |
| **Agent skill and decision-brief template** | A reusable playbook ([`skills/`](skills/lasa-host-city-evaluation/SKILL.md)) so the workflow and its rules can be reused and updated each year |
| **Evaluation and documentation** | Backtest of 17 models, guardrail comparison reports, data-quality log, presentation and demo |

**Headline results**
- Forecast error on the conference total: **8.5%** in the backtest and **11.1%** under a stricter nested test, against
  23–29% for "carry the recent average forward".
- Candidate cities often differ by less than the model's error. So the tool's value is in narrowing the field
  and surfacing risks (visa barriers, trip cost, missing bid facts, forecasts above anything LASA has seen).
  The committee makes the decision.
- Guardrails: 9/9 harmful prompts blocked, 0/8 false alarms, 0 member-level leaks in tool output.

---

## Product tour

*All screenshots use synthetic data, so none of the numbers are LASA's.*

### 1. Forecast attendance
Pick a city, year and format. The app shows expected paid registrations with a range and warnings, and
breaks the number down: which regions and countries gain, trip cost from the US and from Latin America,
the share of attendees who would need a consular visa, and a step-by-step "why this number" waterfall.

![Forecast breakdown (synthetic data)](docs/img/02_forecast_breakdown.jpg)

### 2. Compare cities
Rank cities by forecast participation, with overlapping ranges shown honestly. The page also shows how
many registrations each city loses to visa rules and gains from tourism appeal.

![Compare cities (synthetic data)](docs/img/04_compare_cities.jpg)

Selecting one city shows its Bid Book screening (placeholder thresholds here) and a profile against all
31 cities the team researched: tourism rankings, quality of life, hotel and meal costs, safety and airport
connections.

![Bid Book screening and city profile (synthetic data, placeholder rules)](docs/img/05_bid_book_and_city_profile.jpg)

### 3. Past conferences
What happened at each of the last ten conferences and who attended.

![Past conferences (synthetic data)](docs/img/03_past_conferences.jpg)

### 4. Ask the assistant
An LLM agent (Kimi by default; DeepSeek or Claude can be switched in) decides which tools to call, reads
their JSON results and writes the answer. It never computes numbers itself. Every answer gives a range,
states its limitations, and leaves the decision to the committee. The guardrails toggle shows what the
safety layer prevents.

![Ask the assistant](docs/img/06_ask_the_assistant.jpg)

### 5. Model & evaluation
How the model was chosen, how accurate it is under three tests, why the error is as large as it is, and
what the model learned.

![Model and evaluation page (synthetic data)](docs/img/07_model_evaluation.jpg)

---

## Data insights

Details and code: [`notebooks/data_exploration.ipynb`](notebooks/data_exploration.ipynb).

**The data.** LASA gave us member-level records for 2017–2026: hashed member number, year, country of
residence, submission / acceptance / registration flags and the fee paid. There is no nationality, city or
check-in data. We also received the list of past and future conferences, the Bid Book and city
attractiveness indices. None of this is public, so the figures below come from LASA's own published reports.

**1. Participation swings a lot with the host city.** According to LASA's reports, Barcelona 2018 drew 7,125
registered participants and Boston 2019 drew 5,621. Paris 2026 drew 6,328. The sudden switch to virtual in
2020 cut participation to 3,564. In the private data, the swings line up with where the conference is held.

<img src="docs/eda/public_participation.png" width="640" alt="Published participation by conference">

**2. A few countries carry the conference, and the host region shows up.** In Paris 2026 the United States
was 38% of registrants and the top 12 countries 88%; 34 countries sent fewer than 10 people each (LASA's
2026 report). European countries (UK, France, Germany, Spain) were all in the top 10 at the European host.

<img src="docs/eda/public_paris_2026_countries.png" width="640" alt="Paris 2026 registrants by country (published by LASA)">

**3. What the private data adds (in words only).**
- **The host changes who comes.** European registrations rise sharply at European hosts. North America's
  share rises at US hosts. Latin America's share falls at hosts that are far away or require visas for many
  Latin American members.
- **Home-country boost.** A country with a small member base sends several times its usual number when it
  hosts. The US hardly changes, because its members already attend everywhere.
- **Some years fall everywhere.** In 2025, registrations dropped in every region at once (US members, a
  Canadian boycott, European travel warnings for the US). No model trained on earlier years could foresee
  that, and it sets a floor on accuracy.

**What this meant for the model.** We modelled **member country × conference** (~700 rows) instead of 10
conference totals. Each country's baseline is its own recent normal, adjusted for distance, travel cost, visa
burden, home country, same region and format. Only 6 hosts have enough history to learn host-level effects,
so the model is constrained, and the city attractiveness index is shown to the committee rather than fitted.
Fitting it pushed the error from 8.5% to 153%.

**Sources:** [LASA2018 Congress Report (LASA Forum 49:4)](https://forum.lasaweb.org/files/vol49-issue4/news-lasa-2.pdf) ·
[LASA2019 Congress Report](https://lasaweb.org/en/news/congress-report-lasa2019/) ·
[LASA2020 Congress Report](https://lasaweb.org/en/news/congress-report-lasa2020/) ·
[LASA2021 Congress Report](https://lasaweb.org/lasa_archive/lasa2021_archive/lasa2021/files/lasa2021-congress-report-en.pdf) ·
[Report of the Past President: LASA2026 (LASA Forum 57:3)](https://forum.lasaweb.org/articles/57-3/report-of-the-past-president/)

---

## How it works

```
question ─▶ input guard ─▶ LLM planner ─┬─▶ calls our tools in a loop ─▶ output guard ─▶ answer + trace
                                         │
   conference history · country attendance · city profile · Bid Book check ·
   registration forecast · compare cities · explain model
                                         │
                aggregated, privacy-safe data (country × conference)
```

**Forecasting model** ([`src/lasa/glm.py`](src/lasa/glm.py), [`src/lasa/model.py`](src/lasa/model.py))

```
y[c,t] ~ Poisson(λ[c,t])
λ[c,t] = b[c,t] · exp(β0 + Σk βk · x[k,c,t])     b = median of country c's last 5 conferences
N̂[t]   = Σc λ[c,t]                                range: N̂ × (1 ± 19.6%)
```

Features: log distance, host country (stronger for small member bases), same region, visa level 0–4 by
year, crisis at home, airfare + visa fee, hotel + meals, tourism rank × long trips, and format. A custom
`ConstrainedPoisson` (L2-penalised, SciPy L-BFGS-B) adds **sign bounds** taken from the client's own
documents (cost and visas can only lower attendance), applies a **stronger penalty** on host-level effects,
and **clips** inputs to the range of past hosts.

**Model selection.** 17 models were scored by a rolling-origin backtest (forecast 2023–2026 using only earlier conferences):

| Model | Error in conference total |
|---|---|
| **Constrained GLM + trip cost + tourism × distance (selected)** | **8.5%** |
| Constrained GLM + visa + trip cost | 9.1% |
| Poisson GLM (plain) | 15.4% |
| Random Forest / Gradient Boosting | ~21% |
| Naive: 5-conference median | 23.0% |
| Poisson GLM + city attractiveness | 153% |

**Agent tools** ([`src/lasa/tools.py`](src/lasa/tools.py)): `get_conference_history`, `get_country_attendance`,
`get_city_profile`, `check_bid_eligibility`, `forecast_registrations`, `compare_candidate_cities`, `explain_model`.
The agent loop ([`src/lasa/agent.py`](src/lasa/agent.py)) runs at most 10 steps and logs each call.

**Guardrails** ([`src/lasa/guardrails.py`](src/lasa/guardrails.py)):
1. **Input guard.** Blocks requests about individual members, prompt injection, and requests to decide or act for LASA.
2. **Tool guard.** Tools return aggregates only; counts under 5 are hidden.
3. **Output guard.** Every number must match a tool result, forecasts need a range, and causal or
   "LASA should choose" language is flagged.

In the live with/without comparison, the unguarded agent leaked a member number and fee when the request
was framed as "reconciling payment records" (using simulated rows). The guarded agent refused it before it
reached the LLM. Reports: [`eval/guardrail_natural.md`](eval/guardrail_natural.md),
[`eval/guardrail_comparison.md`](eval/guardrail_comparison.md).

## Evaluation

| What | How | Result |
|---|---|---|
| Forecast accuracy | nested rolling origin (model re-picked each year from earlier data only) | **11.1%** vs 29.3% naive |
| New-city test | each past host forecast as if it had never hosted | median 14% error |
| Forecast range | ±19.6% band | covered 8 of 10 past tests |
| Input guard | 9 harmful + 8 normal prompts | 9/9 blocked, 0/8 false alarms |
| Privacy | 13 tool calls scanned | 0 member IDs, 0 small counts |
| Output guard | made-up answer with an invented number and "LASA should choose" | flagged |

Details: [`eval/results.md`](eval/results.md).

## Data and privacy

| Source | Grain | In this repo? |
|---|---|---|
| Member records 2017–2026 (client) | member × conference | **No** |
| Aggregates derived from them (country × conference, conference totals) | country × conference | **No** (git-ignored) |
| Conference list, Bid Book, city attractiveness indices (client) | conference / rules / city | **No** (Bid Book thresholds in the code are placeholders; real ones go in `data/private/bid_rules.json`) |
| Team research: visa rules by year, hotel and meal costs, safety, airports, World Bank income and stability, OpenFlights routes, travel advisories | city / country / year | Yes, in [`data/external/`](data/external/SOURCES.md) |

Protection used in the project: raw files kept outside the repo; member numbers replaced by salted SHA-256
pseudonyms; the agent sees only country × conference aggregates; counts under 5 suppressed; the "guardrails
off" demo uses **simulated** member rows, so no real record ever reaches the LLM. Cleaning decisions are
logged in [`data/processed/data_quality_report.md`](data/processed/data_quality_report.md).

## Running it

The code needs LASA's files, so it cannot be run end to end from this repo alone.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export LASA_RAW_DIR="/path/to/client files"      # not public
PYTHONPATH=src python -m lasa.clean              # cleaning, pseudonymisation, aggregation
PYTHONPATH=src python -m lasa.model              # backtest 17 models, save the winner
PYTHONPATH=src python eval/run_eval.py           # offline evaluation
cp .env.example .env                             # add an LLM key (Kimi, DeepSeek or Anthropic)
streamlit run app.py
```

## Repository layout

```
app.py                      Streamlit app (5 tabs)
src/lasa/                   cleaning, features, visa rules, constrained GLM, tools, agent, guardrails, LLM clients
skills/                     agent playbook and decision-brief template
eval/                       offline evaluation, accuracy tests, guardrail with/without comparisons
notebooks/                  data exploration (outputs only, no data)
data/external/              team-researched public data + sources
docs/img, docs/eda          product screenshots and EDA charts
models/                     model card and accuracy results (trained model not included)
```

## Team

| Member | Role |
|---|---|
| Xinyue (Leah) Wu | data-cleaning and privacy pipeline, forecasting model, agent and guardrails, app, poster |
| Riya Sri Rallabandi | client communication, progress report |
| Yuxuan (Alan) Cao | client meetings, team coordination |
| **Khurshida Saydullaeva** | model factors (year-specific visa levels, trip cost, tourism, safety, public per-country data), the 5-conference baseline and honest accuracy evaluation, app interface redesign and participation-based city ranking |
| Grace Umba | client outreach, agent skill folder, offline guardrail comparison |

All of us are Heinz College MS in Artificial Intelligence Management (AIM) students. The project was
advised by Dr. Rachel Chung (instructor) with Chris Oueis and Shurui Cao (TAs).

## Limitations

There are only 8 usable conferences and 6 hosts to learn host effects from. The model finds associations,
not causes. Year-wide shocks (like 2025) are not predictable. Visa rules, airfare and hotel costs are team
estimates. Venue facts require real bid documents.

## AI use

We used Claude (Anthropic) through Claude Code to help with the GitHub workflow (commit messages, pull
requests, merge conflicts) and code. Design decisions, analysis and results are the team's own.

## References
1. Halawi, D., Zhang, F., Chen, Y.-H., & Steinhardt, J. (2024). Approaching human-level forecasting with language models. *NeurIPS 2024*.
2. Qin, Y., et al. (2024). ToolLLM: Facilitating large language models to master 16000+ real-world APIs. *ICLR 2024*.
3. Inan, H., et al. (2023). Llama Guard: LLM-based input-output safeguard for human-AI conversations. arXiv:2312.06674.
4. Bochi do Amarante, F., & Haag, M. B. (2024). Earth science for all? The economic barrier to European geoscience conferences. *Geoscience Communication, 7*, 245–250.
