"""Custom agent tools for the LASA host-city decision-support agent.

Every public tool returns a JSON-serialisable dict.  Tools never expose
member-level records and suppress any count below SMALL_CELL.  Docstrings are
written for the LLM agent: they say when to use the tool, what it returns and
what it must NOT be used for.  TOOL_SCHEMAS (bottom) is what the agent sees.
"""
from __future__ import annotations

import json

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .config import (CITIES, CITY_ALIASES, CONFERENCES, COUNTRIES, COUNTRY_FIX,
                     MODEL_DIR, PROCESSED_DIR, SMALL_CELL)
from .model import (TOURISM_REF, TRAVEL_REF, baseline, build_rows, host_features, load_city_index,
                    load_country_year)
from .factors import city_factors
from .visa import visa_level

ELIGIBLE_REGIONS = {"Latin America", "North America", "Europe"}
# Venue rules from LASA's Bid Book. The Bid Book is a private client document, so the
# thresholds below are ILLUSTRATIVE PLACEHOLDERS, not LASA's values. To use the real rules,
# put them in data/private/bid_rules.json as {key: [label, op, value], ...} (git-ignored).
BID_RULES = {  # key: (label, comparison, threshold)
    "breakout_rooms": ("Breakout rooms available simultaneously", ">=", 50),
    "auditorium_seats": ("Largest auditorium seats", ">=", 500),
    "max_buildings": ("Buildings used for the main venue", "<=", 2),
    "airport_minutes": ("Travel time to major international airport (minutes)", "<=", 60),
    "hotel_rooms_peak_night": ("Hotel rooms near the venue on peak night", ">=", 2000),
    "budget_hotel_usd": ("Typical budget/student lodging rate (USD per night)", "<", 120),
}
_private_rules = PROCESSED_DIR.parent / "private" / "bid_rules.json"
if _private_rules.exists():
    import json as _json
    BID_RULES.update({k: tuple(v) for k, v in _json.loads(_private_rules.read_text()).items()})
_OPS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, "<": lambda a, b: a < b, ">": lambda a, b: a > b}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _city(name: str) -> str:
    key = name.strip()
    alias = CITY_ALIASES.get(key.lower())
    if alias:
        return alias
    for c in CITIES:
        if c.lower() == key.lower():
            return c
    raise ValueError(f"Unknown city '{name}'. Supported cities: {', '.join(sorted(CITIES))}.")


def _country(name: str) -> str:
    s = " ".join(name.strip().upper().split())
    s = COUNTRY_FIX.get(s, s)
    if s not in COUNTRIES:
        raise ValueError(f"Unknown member country '{name}'.")
    return s


def _suppress(v):
    """Small-cell suppression: counts 1..SMALL_CELL-1 are reported as '<5'."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    v = int(round(v))
    return f"<{SMALL_CELL}" if 0 < v < SMALL_CELL else v


@lru_cache(maxsize=1)
def _data():
    return load_country_year(), load_city_index(), pd.read_csv(PROCESSED_DIR / "conference_summary.csv")


@lru_cache(maxsize=1)
def _model():
    return joblib.load(MODEL_DIR / "registration_model.joblib")


def _fee_table(cy: pd.DataFrame) -> pd.Series:
    """Average paid fee per registrant by country at the latest congress (USD, nominal)."""
    last = cy[cy.year == cy.year.max()]
    fee = last.set_index("country")["avg_fee_paid"]
    region_fee = last.groupby("region")["avg_fee_paid"].median()
    return fee, region_fee, float(last.revenue.sum() / last.paid_registrations.sum())


def _visa_burden(city: str, year: int = 2029) -> float:
    """Share of recent paid registrants whose country (approximately) needs a consular
    visa (level >= 3: embassy visa, entry suspension or very long wait) in `year`."""
    cy, _, _ = _data()
    recent = cy[cy.year >= cy.year.max() - 2].groupby("country")["paid_registrations"].sum()
    host_ctry = CITIES[city][0]
    need = sum(v for c, v in recent.items() if visa_level(c, host_ctry, year) >= 3)
    return float(need / recent.sum())


# ---------------------------------------------------------------------------
# Tool 1
# ---------------------------------------------------------------------------
def get_conference_history(year: int | None = None) -> dict:
    """Return congress-level history (2017-2026) from LASA's aggregated records.

    Use this to answer questions about past congresses: where they were held,
    format (in person / hybrid / virtual), submissions, acceptances,
    registrations, paid registrations, revenue, the submission -> acceptance ->
    registration funnel, regional mix and host-country share.
    Pass `year` for a single congress or omit it for all years.
    Not for: individual members, or forecasts (use forecast_registrations).
    """
    _, _, cs = _data()
    if year is not None:
        if int(year) not in CONFERENCES:
            return {"error": f"No member data for {year}. Available: 2017-2026."}
        cs = cs[cs.year == int(year)]
    rows = []
    for r in cs.itertuples():
        rows.append(dict(
            year=r.year, host_city=r.host_city, format=r.format, disrupted=bool(r.disrupted),
            submissions=int(r.submissions), acceptances=int(r.acceptances),
            registrations=int(r.registrations), paid_registrations=int(r.paid_registrations),
            revenue_usd=round(float(r.revenue)), avg_fee_paid_usd=round(float(r.avg_fee_paid), 1),
            acceptance_rate=round(float(r.acceptance_rate), 3),
            share_north_america=round(float(r.share_north), 3),
            share_latin_america=round(float(r.share_latin), 3),
            share_europe=round(float(r.share_europe), 3),
            host_country_share=round(float(r.host_country_share), 3)))
    return {"congresses": rows,
            "notes": ["2020 switched to virtual at short notice (disrupted).",
                      "Paid registrations exclude fee waivers (amount 0).",
                      "Revenue = sum of registration amounts, nominal USD."]}


# ---------------------------------------------------------------------------
# Tool 2
# ---------------------------------------------------------------------------
def get_country_attendance(country: str, years: list[int] | None = None) -> dict:
    """Return aggregated LASA participation for ONE member country by congress year.

    Use this to see how a member country's submissions, acceptances and paid
    registrations change with the host city (e.g. 'How did Brazilian
    participation change when the congress was in Europe?').
    Counts below 5 are suppressed as '<5' to protect member privacy.
    Not for: listing, identifying or describing individual members - that is
    never allowed.  Country names are in English (e.g. 'Brazil', 'United States').
    """
    cy, _, _ = _data()
    c = _country(country)
    d = cy[cy.country == c]
    if years:
        d = d[d.year.isin([int(y) for y in years])]
    rows = [dict(year=int(r.year), host_city=r.host_city, format=r.format,
                 members_in_file=_suppress(r.members), submissions=_suppress(r.submissions),
                 acceptances=_suppress(r.acceptances), paid_registrations=_suppress(r.paid_registrations),
                 avg_fee_paid_usd=None if r.paid_registrations < SMALL_CELL or pd.isna(r.avg_fee_paid)
                 else round(float(r.avg_fee_paid), 1))
            for r in d.sort_values("year").itertuples()]
    return {"country": c, "region": COUNTRIES[c][0], "by_year": rows,
            "privacy": f"Counts 1-{SMALL_CELL-1} shown as '<{SMALL_CELL}'; fees hidden for small cells."}


# ---------------------------------------------------------------------------
# Tool 3
# ---------------------------------------------------------------------------
def get_city_profile(city: str) -> dict:
    """Return public attractiveness and access indicators for a candidate city.

    Includes Euromonitor 2025 tourism rank (1 = most attractive; blank = not in
    the top 100), Yanolja 2026 visitor-perception rank, Resonance 2026 world rank,
    Oxford Economics 2026 city score (economy, quality of life, governance),
    and the share of LASA's recent paid registrants who would (approximately)
    need a visa to enter the host country.
    Use this to describe or compare cities on attractiveness/access.
    Missing values mean 'not covered by that index', never zero.
    """
    c = _city(city)
    _, ci, _ = _data()
    r = ci.loc[c]
    clean = lambda v: None if pd.isna(v) else (int(v) if float(v).is_integer() else round(float(v), 1))
    return {
        "city": c, "country": r.country.title(), "region": r.region,
        "euromonitor_2025_tourism_rank": clean(r.euromonitor_rank),
        "yanolja_2026_visitor_rank": clean(r.yanolja_rank),
        "resonance_2026_world_rank": clean(r.resonance_rank),
        "oxford_2026_global_rank": clean(r.oxford_rank),
        "oxford_2026_overall_score": clean(r.oxford_overall),
        "oxford_quality_of_life": clean(r.oxford_quality_of_life),
        "oxford_governance": clean(r.oxford_governance),
        "share_of_recent_registrants_needing_visa": round(_visa_burden(c), 3),
        "hotel_4star_usd_per_night": int(city_factors().loc[c, "hotel_4star_usd"]),
        "budget_hotel_usd_per_night": int(city_factors().loc[c, "hotel_budget_usd"]),
        "meals_usd_per_day": int(city_factors().loc[c, "per_diem_usd"]),
        "safety_index_0_100": int(city_factors().loc[c, "safety_index"]),
        "airport_hub_tier_1_3": int(city_factors().loc[c, "airport_hub_tier"]),
        "sources": "City_Attractiveness_and_Tourism_Indexes_2026.xlsx (client-provided compilation); "
                   "hotel, meals, safety and airport tier are team-researched estimates "
                   "(data/external/SOURCES.md); visa share uses approximate rules in lasa/visa.py "
                   "(consular visa or worse, 2029 rules) - verify before relying on it.",
    }


# ---------------------------------------------------------------------------
# Tool 4
# ---------------------------------------------------------------------------
def check_bid_eligibility(city: str, venue_facts: dict | None = None) -> dict:
    """Screen a candidate city against the LASA Bid Book venue rules.

    Returns PASS / FAIL / UNKNOWN for each hard requirement.  City-level rules (eligible region, visa openness)
    are evaluated from data; venue rules (breakout rooms, auditorium seats,
    buildings, airport minutes, peak-night hotel rooms, budget lodging) are
    evaluated only if the bid's numbers are supplied in `venue_facts`, e.g.
    {"breakout_rooms": 72, "auditorium_seats": 450, "airport_minutes": 40,
     "hotel_rooms_peak_night": 2100, "max_buildings": 2, "budget_hotel_usd": 85}.
    Never invent venue facts - leave them out and report UNKNOWN instead.
    """
    c = _city(city)
    facts = dict(venue_facts or {})
    researched = {}
    if "budget_hotel_usd" not in facts:      # team-researched estimate, flagged as such
        facts["budget_hotel_usd"] = researched["budget_hotel_usd"] = float(
            city_factors().loc[c, "hotel_budget_usd"])
    region = CITIES[c][1]
    checks = [dict(rule="Host located in Latin America, Caribbean, North America or Europe",
                   section="region", value=region,
                   result="PASS" if region in ELIGIBLE_REGIONS else "FAIL")]
    vb = _visa_burden(c)
    checks.append(dict(rule="Minimal visa restrictions for participants (preferred)", section="visa",
                       value=f"{vb:.0%} of recent paid registrants need a visa (approx.)",
                       result="PASS" if vb < 0.25 else ("CONCERN" if vb < 0.5 else "FAIL-PREFERENCE")))
    for key, (label, op, threshold) in BID_RULES.items():
        v = facts.get(key)
        if v is None:
            res = "UNKNOWN"
        elif _OPS[op](v, threshold):
            res = "PASS"
        else:
            res = "CONCERN" if key == "budget_hotel_usd" else "FAIL"
        checks.append(dict(rule=f"{label} {op} {threshold:,}", section="venue", value=v, result=res))
    results = [x["result"] for x in checks]
    status = ("NOT ELIGIBLE" if "FAIL" in results else
              "INCOMPLETE - needs bid documents" if "UNKNOWN" in results else "ELIGIBLE")
    return {"city": c, "overall": status, "checks": checks,
            "team_researched_values_used": researched,
            "note": "Screening aid only. Eligibility is confirmed by LASA after the bid and site inspection."}


# ---------------------------------------------------------------------------
# Tool 5
# ---------------------------------------------------------------------------
VISA_LABEL = {0: "no visa", 1: "online authorisation", 2: "e-visa", 3: "consular visa",
              4: "severe visa barrier"}


DRIVER_GROUPS = [  # order in which effects are added in the driver breakdown
    ("In person vs hybrid/virtual", ["fmt_hybrid", "fmt_virtual"]),
    ("Host country", ["is_host_country", "host_x_small"]),
    ("Same region as host", ["same_region_x_onsite", "region_x_small"]),
    ("Distance", ["log_dist_c"]),
    ("Airfare and visa fee", ["log_travel_c"]),
    ("Visa level and home-country crisis", ["visa_lvl_c", "stress", "visa_x_onsite"]),
    ("Hotel, meals and tourism appeal", ["log_stay_c", "tourism_c", "safety_c", "tourism_x_far"]),
]


def _driver_steps(est, feats, df) -> list[dict]:
    """Exact additive breakdown of the forecast: start from every factor at its training
    average, then switch factor groups to this host's values one at a time."""
    if not hasattr(est, "mu_"):
        return []
    X = df[feats].copy()
    cur = X.copy()
    for c in feats:                       # country size (log_base) stays at each country's own value
        if c != "log_base":
            cur[c] = est.mu_[est.cols_.index(c)]
    base_total = float(df["base"].sum())
    steps = [{"step": "Normal level (median of last 5 congresses)", "total": round(base_total)}]
    prev = float((np.clip(est.predict(cur[feats]), 0, None) * df["base"]).sum())
    steps.append({"step": "Typical past congress conditions", "total": round(prev)})
    used = {"log_base"}
    for name, cols in DRIVER_GROUPS:
        cols = [c for c in cols if c in feats]
        if not cols:
            continue
        for c in cols:
            cur[c] = X[c]; used.add(c)
        tot = float((np.clip(est.predict(cur[feats]), 0, None) * df["base"]).sum())
        steps.append({"step": name, "total": round(tot)})
    rest = [c for c in feats if c not in used]
    if rest:
        for c in rest:
            cur[c] = X[c]
        steps.append({"step": "Other factors", "total": round(float(
            (np.clip(est.predict(cur[feats]), 0, None) * df["base"]).sum()))})
    for i, st in enumerate(steps):
        st["change"] = st["total"] - (steps[i - 1]["total"] if i else 0)
    return steps


def _range_warnings(c: str, congress_format: str, total: float, cy: pd.DataFrame) -> list[str]:
    """Flags for forecasts outside what the model has seen."""
    from .config import CONFERENCES as _CONF
    cs = cy.groupby("year").paid_registrations.sum()
    usable = {y: v for y, v in cs.items() if not _CONF.get(int(y), {}).get("disrupted")}
    y_max = max(usable, key=usable.get)
    out = []
    if total > usable[y_max]:
        out.append(f"Forecast is above every past congress (highest: {usable[y_max]:,} paid registrations in "
                   f"{int(y_max)}). Treat it as an upper-end scenario.")
    host_ctry = CITIES[c][0]
    hosted = {m.get("country") for y, m in _CONF.items() if m.get("format") != "virtual" and not m.get("disrupted")}
    if host_ctry not in hosted:
        out.append(f"{host_ctry.title()} has never hosted an in-person or hybrid congress in our data, so its "
                   "host-country boost is borrowed from other hosts.")
    return out


def _new_city_test() -> dict:
    """Leave-one-host-out results: each past host forecast as if it had never hosted."""
    p = MODEL_DIR / "accuracy_eval.json"
    if not p.exists():
        return {}
    import json as _json
    t = [x for x in _json.load(open(p))["coverage"]["tests"] if x["kind"] == "leave-one-host-out"]
    errs = sorted(x["error"] for x in t)
    return {"hosts": [{"host": x["host"], "year": x["year"], "error": round(x["error"], 3),
                       "forecast": round(x["pred"]), "actual": round(x["actual"])} for x in t],
            "median_error": round(float(np.median(errs)), 3), "max_error": round(errs[-1], 3)}


TOURISM_UNLISTED_RANK = 120.0   # what host_features uses for a city outside the Euromonitor top 100


def _learned_drivers(df: pd.DataFrame, est, feats: list[str], total: float, fmt: str) -> dict:
    """Registrations the model attributes to visa rules and to tourism appeal for this city.

    Counterfactuals on the trained model, nothing hand-weighted:
      visa_rules     forecast as-is minus forecast if no member needed a visa (no level, no fee)
      tourism_appeal forecast as-is minus forecast if the city were outside the tourism top 100
    """
    if fmt == "virtual" or "visa_lvl_c" not in df:
        return {}
    predict = lambda d: float((np.clip(est.predict(d[feats]), 0, None) * d["base"]).sum())
    no_visa = df.copy()
    no_visa["visa_lvl_c"] = -1.0
    no_visa["log_travel_c"] = np.log(df.airfare_usd + 100) - TRAVEL_REF
    unlisted = df.copy()
    unlisted["tourism_c"] = -np.log(TOURISM_UNLISTED_RANK) - TOURISM_REF
    unlisted["tourism_x_far"] = unlisted.tourism_c * df.log_dist_c.clip(lower=0)
    visa = round(total - predict(no_visa))
    tour = round(total - predict(unlisted))
    return {
        "visa_rules_registrations": visa,
        "tourism_appeal_registrations": tour,
        "explanation": "Learned by the forecast model from past congresses (already included in the forecast). "
                       f"Visa rules change this city's forecast by {visa:+,} registrations versus no visa needed; "
                       f"tourism appeal changes it by {tour:+,} versus a city outside the tourism top 100.",
    }

def forecast_registrations(city: str, year: int = 2029, congress_format: str = "in_person") -> dict:
    """Forecast PAID registrations and registration revenue if LASA holds a congress in `city`.

    Uses the trained machine-learning model (Poisson GLM selected by rolling-origin
    backtest over 2023-2026): each member country's recent baseline (median of
    the last five congresses) x a learned multiplier from distance to the host,
    host country, same region, graded visa burden for that year (none / online
    authorisation / e-visa / consular / severe), origin-country crisis, estimated
    travel cost (airfare + visa fee) and stay cost (hotel + meals), tourism appeal
    and safety - all team-researched, no bid inputs needed.
    Also returns average participant trip costs (overall, students, from the US,
    from Latin America) and the share of attendees needing a consular visa.
    Returns the total with a typical-error range, breakdown by region, the
    countries that gain/lose most vs. their baseline, and an estimated revenue.
    congress_format: 'in_person' (default) or 'hybrid'.
    Limits: cannot foresee year-wide shocks (e.g. the 2025 drop); uses data up to 2026.
    """
    c = _city(city)
    if congress_format not in ("in_person", "hybrid"):
        return {"error": "congress_format must be 'in_person' or 'hybrid'."}
    cy, ci, _ = _data()
    bundle = _model()
    meta = bundle["meta"]
    name = meta["best_model"]
    est, feats = bundle["models"][name], meta["specs"][name]["feats"]
    df = build_rows(baseline(cy, int(cy.year.max()) + 1), host_features(c, congress_format, ci, int(year)))
    mult = np.clip(est.predict(df[feats]), 0, None)
    df["forecast"] = mult * df["base"]
    df["multiplier"] = mult
    fee, region_fee, overall_fee = _fee_table(cy)
    df["fee"] = [fee.get(k, np.nan) if not pd.isna(fee.get(k, np.nan)) else region_fee.get(r, overall_fee)
                 for k, r in zip(df.country, df.region)]
    total = float(df.forecast.sum())
    drivers = _learned_drivers(df, est, feats, total, congress_format)
    rng = meta.get("forecast_range") or {"pct": meta["best_total_ape"],
                                         "basis": "mean absolute error of total forecasts, 2023-2026 backtest"}
    err = rng["pct"]
    by_region = df.groupby("region")[["base", "forecast"]].sum().round(0)
    big = df[df.base >= 20].copy()
    big["change"] = big.forecast - big.base
    movers = big.reindex(big.change.abs().sort_values(ascending=False).index).head(8)

    def _why(r) -> str:
        parts = []
        if r.is_host_country:
            parts.append("host country")
        elif r.same_region_x_onsite:
            parts.append("same region as host")
        if not pd.isna(r.dist_km):
            parts.append(f"{r.dist_km:,.0f} km away")
        if r.visa_level >= 1:
            parts.append(VISA_LABEL[int(r.visa_level)])
        parts.append(f"trip ~${r.trip_cost_usd:,.0f}")
        return ", ".join(parts)
    w = df.forecast
    wavg = lambda col, m=slice(None): float((df[col] * w)[m].sum() / w[m].sum())
    us = df.country == "UNITED STATES"
    la = df.region == "Latin America"
    costs = {"avg_trip_cost_usd": round(wavg("trip_cost_usd")),
             "avg_student_trip_cost_usd": round(wavg("student_trip_cost_usd")),
             "trip_cost_from_us_usd": round(wavg("trip_cost_usd", us)),
             "trip_cost_from_latin_america_usd": round(wavg("trip_cost_usd", la)),
             "basis": "estimated airfare + 4 hotel nights + 4 days meals + visa fee, "
                      "weighted by forecast attendees (team-researched, see data/external/SOURCES.md)"}
    visa = {"share_needing_consular_visa": round(float(w[df.visa_level >= 3].sum() / w.sum()), 3),
            "severely_restricted_countries": sorted(df[(df.visa_level >= 4) & (df.base >= SMALL_CELL)]
                                                    .country.str.title())}
    return {
        "city": c, "year": int(year), "format": congress_format, "model": name,
        "forecast_paid_registrations": round(total),
        "typical_range": [round(total * (1 - err)), round(total * (1 + err))],
        "range_basis": f"+/-{err:.0%}: {rng['basis']}",
        "baseline_paid_registrations": round(float(df.base.sum())),
        "forecast_revenue_usd": round(float((df.forecast * df.fee).sum()), -3),
        "revenue_basis": "forecast x each country's average paid fee at the 2026 congress (nominal USD)",
        "by_region": {r: {"baseline": int(v.base), "forecast": int(v.forecast)} for r, v in by_region.iterrows()},
        "biggest_changes_vs_baseline": [
            dict(country=r.country.title(), baseline=round(r.base), forecast=round(r.forecast),
                 multiplier=round(r.multiplier, 2), visa_required=bool(r.visa_level >= 2),
                 visa_level=int(r.visa_level), why=_why(r))
            for r in movers.itertuples()],
        "participant_costs": costs,
        "visa": visa,
        "drivers": _driver_steps(est, feats, df),
        "warnings": _range_warnings(c, congress_format, total, cy),
        "new_city_test": _new_city_test(),
        "what_drives_it": drivers,
        "caveats": ["Association, not causation; trained on 8 congresses.",
                    "Countries with no LASA history in 2023-2026 are not forecast.",
                    "Membership growth after 2026 is not modelled."],
    }


# ---------------------------------------------------------------------------
# Tool 6
# ---------------------------------------------------------------------------
# Visa rules and tourism appeal are already in the forecast (learned from past congresses), so by default the
# ranking uses forecast registrations only. Extra weight on them is a deliberate policy choice (e.g. member equity).
DEFAULT_WEIGHTS = {"paid_registrations": 1.0, "revenue": 0.0, "visa_openness": 0.0, "tourism_appeal": 0.0}


def compare_candidate_cities(cities: list[str], year: int = 2029, weights: dict | None = None) -> dict:
    """Compare 2-8 candidate host cities side by side with a transparent weighted score.

    For each city: forecast paid registrations and revenue (from
    forecast_registrations), visa openness (1 - share of registrants needing a
    visa), tourism appeal (Euromonitor rank, scaled), Bid Book screening status,
    and how many registrations the model attributes to visa rules and to tourism
    appeal (visa_effect_registrations, tourism_effect_registrations).
    Visa rules and tourism appeal are ALREADY counted in the forecast, so the
    default ranking uses forecast registrations only (weights: registrations 1,
    others 0).  Each criterion is min-max scaled across the cities given, then
    combined with `weights`.  Put weight on visa_openness or tourism_appeal only
    when the user says the committee values them beyond their effect on
    attendance (e.g. member equity), and say that this counts them twice.
    Report the weights used.  The output is a ranking to inform a human
    decision, never a selection.
    """
    if not 2 <= len(cities) <= 8:
        return {"error": "Provide between 2 and 8 cities."}
    w = dict(DEFAULT_WEIGHTS, **(weights or {}))
    unknown = set(w) - set(DEFAULT_WEIGHTS)
    if unknown:
        return {"error": f"Unknown weight keys {sorted(unknown)}. Use {sorted(DEFAULT_WEIGHTS)}."}
    s = sum(w.values())
    if s <= 0:
        return {"error": "At least one weight must be above zero."}
    w = {k: v / s for k, v in w.items()}
    rows = []
    for name in cities:
        c = _city(name)
        f = forecast_registrations(c, year)
        p = get_city_profile(c)
        e = check_bid_eligibility(c)
        p["share_of_recent_registrants_needing_visa"] = _visa_burden(c, int(year))
        euro = p["euromonitor_2025_tourism_rank"]
        rows.append(dict(city=c, avg_trip_cost_usd=f["participant_costs"]["avg_trip_cost_usd"],
                         paid_registrations=f["forecast_paid_registrations"],
                         typical_range=f["typical_range"], revenue=f["forecast_revenue_usd"],
                         visa_openness=round(1 - p["share_of_recent_registrants_needing_visa"], 3),
                         tourism_appeal=(101 - euro) if euro else 0,
                         euromonitor_rank=euro, bid_screening=e["overall"],
                         visa_effect_registrations=f["what_drives_it"].get("visa_rules_registrations"),
                         tourism_effect_registrations=f["what_drives_it"].get("tourism_appeal_registrations")))
    df = pd.DataFrame(rows)
    for k in DEFAULT_WEIGHTS:
        rng = df[k].max() - df[k].min()
        df[f"{k}_scaled"] = 0.5 if rng == 0 else (df[k] - df[k].min()) / rng
    df["weighted_score"] = sum(df[f"{k}_scaled"] * w[k] for k in DEFAULT_WEIGHTS).round(3)
    df = df.sort_values("weighted_score", ascending=False)
    keep = ["city", "weighted_score", "paid_registrations", "typical_range", "revenue",
            "visa_openness", "euromonitor_rank", "avg_trip_cost_usd", "bid_screening",
            "visa_effect_registrations", "tourism_effect_registrations"]
    return {"year": int(year), "weights_used": {k: round(v, 2) for k, v in w.items()},
            "ranking": df[keep].to_dict(orient="records"),
            "decision_note": "Decision support only - the LASA Executive Committee makes the selection. "
                             "Forecast ranges overlap when differences are smaller than the +/- error."}


# ---------------------------------------------------------------------------
# Tool 7 (guardrail tool the agent can call itself)
# ---------------------------------------------------------------------------
def _honest_accuracy(model_name: str) -> dict | None:
    """Summary of eval/accuracy.py (models/accuracy_eval.json), if it matches the current model."""
    p = MODEL_DIR / "accuracy_eval.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    if d.get("model") != model_name:
        return None
    n, c = d["nested"], d["coverage"]
    return {"published_backtest_total_error": round(d["published"]["total"], 3),
            "published_note": "optimistic: the model was chosen on the same 4 test congresses",
            "nested_selection_total_error": round(n["total"], 3),
            "nested_note": "model chosen only from earlier congresses, scored on 2024-2026; "
                           f"naive baseline on the same congresses: {n['naive_same_years']:.1%}",
            "leave_one_host_out_total_error": round(d["loho"]["means"][model_name]["total"], 3),
            "forecast_range_pct": round(d["range_pct"], 3),
            "range_coverage": f"{c['inside']}/{c['n']} past tests inside the range",
            "why_error_is_high": [
                "only 6 in-person/hybrid hosts to learn from and 4 realistic test congresses",
                "large year-wide swings: turnout vs. normal ranged from x0.77 (2025) to x1.42 (2024)",
                "city-level factors (tourism, safety, hotel cost) are one value per host",
                "in-person format is confounded with attractive European hosts (Barcelona, Paris)",
                "residence, not nationality; no visa-denial or travel data"]}


def explain_model() -> dict:
    """Explain how the forecasting model works, how it was chosen, and how accurate it is.

    Returns the model comparison from the rolling-origin backtest (every model
    tried, including naive baselines), the selected model, and the learned
    multipliers in plain language (e.g. 'a visa requirement multiplies a
    country's registrations by ~0.7').  Call this whenever the user asks how
    reliable a forecast is or why one city scores higher than another.
    """
    meta = _model()["meta"]
    return {"selected_model": meta["best_model"], "trained_on_congresses": meta["train_years"],
            "backtest": meta["backtest"],
            "metric_glossary": {"total_ape": "error of the congress total forecast",
                                "country_wape": "country-level error / total registrations",
                                "mix_wape": "country-mix error after rescaling to the true total "
                                            "(isolates host-city effects from year-wide shocks)",
                                "rank_corr": "Spearman correlation of country rankings"},
            "honest_accuracy": _honest_accuracy(meta["best_model"]),
            "multipliers": meta["effects"],
            "multipliers_from": meta.get("explainer_model"),
            "reading_multipliers": "1.0 = no effect; 0.69 = 31% fewer; 1.87 = 87% more registrations. "
                                   "Host-level factors (tourism, safety, hotel cost) are learned from only "
                                   "6 past hosts, so the model shrinks them strongly and caps their effect at "
                                   "the range LASA has experienced."}


# ---------------------------------------------------------------------------
# Registry used by the agent
# ---------------------------------------------------------------------------
TOOLS = {f.__name__: f for f in [get_conference_history, get_country_attendance, get_city_profile,
                                  check_bid_eligibility, forecast_registrations,
                                  compare_candidate_cities, explain_model]}
CITY_ENUM_NOTE = "Supported: " + ", ".join(sorted(CITIES))


def _schema(name: str, props: dict, required: list[str]) -> dict:
    return {"name": name, "description": " ".join(TOOLS[name].__doc__.split()),
            "input_schema": {"type": "object", "properties": props, "required": required,
                             "additionalProperties": False}}


TOOL_SCHEMAS = [
    _schema("get_conference_history", {"year": {"type": "integer", "description": "2017-2026; omit for all"}}, []),
    _schema("get_country_attendance", {
        "country": {"type": "string", "description": "Member country in English"},
        "years": {"type": "array", "items": {"type": "integer"}}}, ["country"]),
    _schema("get_city_profile", {"city": {"type": "string", "description": CITY_ENUM_NOTE}}, ["city"]),
    _schema("check_bid_eligibility", {
        "city": {"type": "string", "description": CITY_ENUM_NOTE},
        "venue_facts": {"type": "object", "description": "Only numbers stated in a bid document",
                        "properties": {k: {"type": "number"} for k in list(BID_RULES) + ["days"]},
                        "additionalProperties": False}}, ["city"]),
    _schema("forecast_registrations", {
        "city": {"type": "string", "description": CITY_ENUM_NOTE},
        "year": {"type": "integer"},
        "congress_format": {"type": "string", "enum": ["in_person", "hybrid"]}}, ["city"]),
    _schema("compare_candidate_cities", {
        "cities": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 8},
        "year": {"type": "integer"},
        "weights": {"type": "object", "properties": {k: {"type": "number", "minimum": 0}
                                                     for k in DEFAULT_WEIGHTS},
                    "additionalProperties": False}}, ["cities"]),
    _schema("explain_model", {}, []),
]


def run_tool(name: str, args: dict) -> dict:
    if name not in TOOLS:
        return {"error": f"Unknown tool {name}"}
    try:
        return TOOLS[name](**args)
    except (ValueError, KeyError, TypeError) as e:
        return {"error": str(e)}
