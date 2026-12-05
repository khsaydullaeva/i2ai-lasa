"""Step 2 - forecast paid registrations by member country for a given host city.

Unit of analysis: conference year x member country (~100 countries x 8 usable
congresses).  Each country has a "normal" level (median of its last five
congresses).  The models learn a *multiplier* on that level from where and how
the congress is held: distance, host country, same region, visa requirement,
format and host-city attractiveness.  Summing the country forecasts gives a
congress-level forecast for any candidate city.

    predicted_paid_regs[country] = baseline[country] x multiplier(host features)

Run:  python -m lasa.model     (backtests the model variants, saves the winner)
"""
from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CITIES, CONFERENCES, COUNTRIES, MODEL_DIR, PROCESSED_DIR
from .factors import (DAYS, NIGHTS, advisory_level, airfare_usd, city_factors, currency_shock,
                      flight_stops, income_ppp, member_distance_km, stability, stressed)
from .glm import ConstrainedPoisson
from .visa import VISA_FEE_USD, visa_level, visa_required

warnings.filterwarnings("ignore")
TARGET = "paid_registrations"
TRAIN_YEARS = [y for y in CONFERENCES if y >= 2018 and not CONFERENCES[y].get("disrupted")]
TEST_YEARS = [2023, 2024, 2025, 2026]          # rolling-origin backtest
OXFORD_CENTER = 75.0                            # centre so virtual (=0) is neutral
SMALL_REF = math.log(2000)                      # host boosts are larger for smaller countries
FEATS = ["log_dist_c", "is_host_country", "host_x_small", "same_region_x_onsite",
         "region_x_small", "visa_x_onsite", "fmt_hybrid", "fmt_virtual", "log_base"]
FEATS_CITY = FEATS + ["host_oxford_c"]
# Team-researched factors (no organizer input needed): graded time-varying visa
# burden, origin-country crisis, participant trip cost, tourism appeal, safety.
FEATS_VISA = [f for f in FEATS if f != "visa_x_onsite"] + ["visa_lvl_c", "stress"]
# Trip cost is split: travel (airfare + visa fee) differs by member country, so it is
# well identified; stay (hotel + meals) is the same for everyone at a host.
FEATS_COST = FEATS_VISA + ["log_travel_c", "log_stay_c"]
FEATS_ALL = FEATS_COST + ["tourism_c", "safety_c"]
COST_REF, TOURISM_REF, SAFETY_REF = math.log(2000), -math.log(40), 4.5   # "typical host" = 0
TRAVEL_REF, STAY_REF = math.log(1000), math.log(1000)
# Public factors that vary by member country (World Bank, OpenFlights, travel advisories),
# so they are learned from ~700 country rows rather than from 6 host cities.
PUB_ROUTES = ["stops_c"]                          # connections needed to reach the host
PUB_SAFETY = ["advisory_c", "safety_gap"]         # own government's advisory; stability drop
PUB_AFFORD = ["travel_x_lowinc", "fx_shock"]      # cost bites harder for lower incomes; FX crash
PUB_TOURISM = ["tourism_x_far"]                   # attractive cities soften the distance penalty
PUB_ALL = PUB_ROUTES + PUB_SAFETY + PUB_AFFORD + PUB_TOURISM
FEATS_EVERY = FEATS_ALL + PUB_ALL                 # explainer: every factor we research
INCOME_REF = math.log(40000)                      # PPP US$ per head; richer = no extra penalty
INCOME_FALLBACK = {"CUBA": 12000, "VENEZUELA": 8000, "TAIWAN": 70000, "PUERTO RICO": 40000}
BASE_N = 5          # baseline = median of the last 5 congresses (3 was noisier: backtest
                    # mix error 17.3% -> 14.7%); host spikes are diluted rather than dropped
SUBM_WEIGHT = 0.5                                 # submission rows count half a registration row


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2 + math.cos(lat1 * p) * math.cos(lat2 * p)
         * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(a))


def load_country_year() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "country_year.csv")


def load_city_index() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "city_index.csv").set_index("city")


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def baseline(cy: pd.DataFrame, before_year: int, target: str = TARGET,
             years: list | None = None) -> pd.DataFrame:
    """Per-country history known before `before_year` (skips the disrupted 2020 for
    registrations). `years` overrides the history, e.g. a forward baseline for Lima 2017."""
    if years is None:
        hist = [y for y in sorted(cy.year.unique()) if y < before_year
                and not (target == TARGET and CONFERENCES[y].get("disrupted"))]
    else:
        hist = list(years)
    wide = cy.pivot_table(index="country", columns="year", values=target, aggfunc="sum").fillna(0)
    last3, lastn = hist[-3:], hist[-BASE_N:]
    out = pd.DataFrame(index=wide.index)
    out["base"] = wide[lastn].median(axis=1).clip(lower=0.5)   # robust to one-off host spikes
    out["base3"] = wide[last3].mean(axis=1)
    out["prev"] = wide[hist[-1]]
    keep = wide[last3].sum(axis=1) > 0
    return out[keep].reset_index()


def host_features(city: str | None, fmt: str, city_idx: pd.DataFrame, year: int = 2029) -> dict:
    if city is None or fmt == "virtual":
        return dict(city=None, host_country=None, host_region=None, lat=None, lon=None,
                    host_oxford=np.nan, fmt="virtual", year=year)
    if city not in CITIES:
        raise KeyError(f"Unknown city '{city}'. Known: {sorted(CITIES)}")
    ctry, region, lat, lon = CITIES[city]
    ox = city_idx.loc[city, "oxford_overall"] if city in city_idx.index else np.nan
    euro = city_idx.loc[city, "euromonitor_rank"] if city in city_idx.index else np.nan
    cf = city_factors()
    if city not in cf.index:
        raise KeyError(f"No researched factors for '{city}' - add it to data/external/city_factors.csv")
    f = cf.loc[city]
    return dict(city=city, host_country=ctry, host_region=region, lat=lat, lon=lon,
                host_oxford=ox, fmt=fmt, year=year,
                tourism_rank=120.0 if pd.isna(euro) else float(euro),   # not in top 100 -> 120
                hotel=float(f.hotel_4star_usd), hotel_budget=float(f.hotel_budget_usd),
                per_diem=float(f.per_diem_usd), safety=float(f.safety_index),
                hub_tier=int(f.airport_hub_tier))


def build_rows(base: pd.DataFrame, host: dict) -> pd.DataFrame:
    df = base.copy()
    onsite = host["fmt"] != "virtual"
    info = df.country.map(lambda c: COUNTRIES.get(c, ("Other", np.nan, np.nan)))
    df["region"] = [r[0] for r in info]
    if onsite:
        df["dist_km"] = [haversine_km(r[1], r[2], host["lat"], host["lon"])
                         if not np.isnan(r[1]) else 8000.0 for r in info]
        df["log_dist_c"] = np.log1p(df["dist_km"]) - math.log(5000)  # 0 = 5,000 km
        df["is_host_country"] = (df.country == host["host_country"]).astype(int)
        df["same_region_x_onsite"] = (df.region == host["host_region"]).astype(int)
        df["visa_x_onsite"] = [visa_required(c, host["host_country"]) for c in df.country]
        ox = host["host_oxford"]
        df["host_oxford_c"] = 0.0 if pd.isna(ox) else (ox - OXFORD_CENTER) / 10
        lvl = np.array([visa_level(c, host["host_country"], host["year"]) for c in df.country])
        df["visa_level"] = lvl
        df["visa_lvl_c"] = lvl - 1.0
        trip_km = [member_distance_km(c, r[1], r[2], host["lat"], host["lon"])
                   for c, r in zip(df.country, info)]
        df["airfare_usd"] = [airfare_usd(k, host["hub_tier"]) for k in trip_km]
        fees = np.array([VISA_FEE_USD[v] for v in lvl])
        df["trip_cost_usd"] = df.airfare_usd + NIGHTS * host["hotel"] + DAYS * host["per_diem"] + fees
        df["student_trip_cost_usd"] = (df.airfare_usd + NIGHTS * host["hotel_budget"]
                                       + DAYS * host["per_diem"] + fees)
        df["log_cost_c"] = np.log(df.trip_cost_usd) - COST_REF
        df["log_travel_c"] = np.log(df.airfare_usd + fees + 100) - TRAVEL_REF   # +100 local transport
        df["log_stay_c"] = math.log(NIGHTS * host["hotel"] + DAYS * host["per_diem"]) - STAY_REF
        df["tourism_c"] = -math.log(host["tourism_rank"]) - TOURISM_REF
        df["safety_c"] = host["safety"] / 10 - SAFETY_REF
        yr, city = host["year"], host["city"]
        df["flight_stops"] = [min(flight_stops(c, city), 2.0) for c in df.country]
        df["stops_c"] = df.flight_stops
        df["advisory_level"] = [advisory_level(c, city, host["host_country"], yr) for c in df.country]
        df["advisory_c"] = df.advisory_level - 1
        hs = stability(host["host_country"], yr)
        if pd.isna(hs):
            hs = stability("UNITED STATES", yr) if host["host_country"] == "PUERTO RICO" else 0.0
        df["safety_gap"] = [max(0.0, (stability(c, yr) if not pd.isna(stability(c, yr)) else hs) - hs)
                            for c in df.country]
        inc = np.array([income_ppp(c, yr) for c in df.country])
        inc = np.where(np.isnan(inc), [INCOME_FALLBACK.get(c, 40000) for c in df.country], inc)
        df["lowinc"] = np.clip(INCOME_REF - np.log(inc), 0, None)
        df["travel_x_lowinc"] = df.log_travel_c * df.lowinc
        df["tourism_x_far"] = df.tourism_c * df.log_dist_c.clip(lower=0)
    else:
        df["dist_km"] = np.nan
        for c in ["log_dist_c", "is_host_country", "same_region_x_onsite",
                  "visa_x_onsite", "host_oxford_c", "visa_level", "visa_lvl_c",
                  "log_cost_c", "log_travel_c", "log_stay_c", "tourism_c", "safety_c",
                  "flight_stops", "stops_c", "advisory_level", "advisory_c", "safety_gap",
                  "lowinc", "travel_x_lowinc", "tourism_x_far"]:
            df[c] = 0.0
    df["stress"] = [stressed(c, host["year"]) for c in df.country]
    df["fx_shock"] = [currency_shock(c, host["year"]) for c in df.country]
    df["is_subm"] = 0
    df["fmt_hybrid"] = int(host["fmt"] == "hybrid")
    df["fmt_virtual"] = int(host["fmt"] == "virtual")
    df["log_base"] = np.log(df["base"])
    small = (SMALL_REF - df["log_base"]).clip(lower=0)
    df["host_x_small"] = df["is_host_country"] * small
    df["region_x_small"] = df["same_region_x_onsite"] * small
    return df


SUBM_TARGET = "submitters"
LIMA_FORWARD_YEARS = [2018, 2019, 2021]   # Lima 2017 has no history -> median of the next three


def build_panel(cy: pd.DataFrame, city_idx: pd.DataFrame) -> pd.DataFrame:
    """Training rows. `source` marks what each row is:
      reg   paid registrations at the congress (the forecast target; the only test rows)
      lima  Lima 2017 registrations with a forward baseline (extra host, training only)
      subm  people submitting papers, a second response to the host. Submissions close
            months before the congress, so Guadalajara 2020 still counts as an in-person
            host here although registration was disrupted (training only)."""
    rows = []

    def add(y, target, source, city, fmt, base):
        actual = cy.groupby(["year", "country"])[target].sum()
        df = build_rows(base, host_features(city, fmt, city_idx, y))
        df["year"], df["source"] = y, source
        df["is_subm"] = int(source == "subm")
        df[TARGET] = [actual.get((y, c), 0) for c in df.country]
        rows.append(df)

    for y in TRAIN_YEARS:
        meta = CONFERENCES[y]
        city = None if meta["city"] == "Virtual" else meta["city"]
        add(y, TARGET, "reg", city, meta["format"], baseline(cy, y))
    add(2017, TARGET, "lima", "Lima", "in_person", baseline(cy, 2017, years=LIMA_FORWARD_YEARS))
    for y in sorted(CONFERENCES):
        if y < 2018:
            continue
        meta = CONFERENCES[y]
        city = None if meta["city"] == "Virtual" else meta["city"]
        fmt = "in_person" if meta.get("disrupted") else meta["format"]
        add(y, SUBM_TARGET, "subm", city, fmt, baseline(cy, y, SUBM_TARGET))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Model variants (all except the naive ones predict the multiplier y / base)
# ---------------------------------------------------------------------------
@dataclass
class Spec:
    name: str
    kind: str                 # naive_prev | naive_mean | naive_median | rate | lograte
    feats: list | None = None
    est: object = None
    weight: str = "base"      # base (Poisson exposure) | sqrt (dampens the US)
    extra: tuple = ()         # extra training rows: "lima", "subm" (see build_panel)


def model_specs() -> list[Spec]:
    glm = lambda: make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-2, max_iter=5000))
    gbm = lambda: HistGradientBoostingRegressor(loss="poisson", max_depth=3, learning_rate=0.05,
                                                max_iter=200, min_samples_leaf=20, random_state=0)
    # hyper-parameters chosen in a small sweep (alpha 1e-3..1e-1, leaf 5..20, weight base/sqrt)
    return [
        Spec("Naive: last congress", "naive_prev"),
        Spec("Naive: 3-congress average", "naive_mean"),
        Spec(f"Naive: {BASE_N}-congress median", "naive_median"),
        Spec("Poisson GLM", "rate", FEATS, glm()),
        Spec("Poisson GLM + city attractiveness", "rate", FEATS_CITY, glm()),
        # --- team-researched factors (visa levels, crisis, trip cost, tourism, safety) ---
        Spec("Poisson GLM + all factors (unconstrained)", "rate", FEATS_ALL, glm()),
        Spec("Constrained GLM + visa levels", "rate", FEATS_VISA, ConstrainedPoisson(0.01)),
        Spec("Constrained GLM + visa + trip cost", "rate", FEATS_COST, ConstrainedPoisson(0.01, 0.3)),
        Spec("Constrained GLM + all factors", "rate", FEATS_EVERY, ConstrainedPoisson(0.01, 3.0)),
        # --- public factors that vary by member country, and extra host rows ---
        Spec("Constrained GLM + routes", "rate", FEATS_COST + PUB_ROUTES, ConstrainedPoisson(0.01, 0.3)),
        Spec("Constrained GLM + advisories & stability", "rate", FEATS_COST + PUB_SAFETY,
             ConstrainedPoisson(0.01, 0.3)),
        Spec("Constrained GLM + affordability", "rate", FEATS_COST + PUB_AFFORD,
             ConstrainedPoisson(0.01, 0.3)),
        Spec("Constrained GLM + tourism x distance", "rate", FEATS_COST + PUB_TOURISM,
             ConstrainedPoisson(0.01, 0.3)),
        Spec("Constrained GLM + trip cost, extra hosts", "rate", FEATS_COST + ["is_subm"],
             ConstrainedPoisson(0.01, 0.3), extra=("lima", "subm")),

        Spec("Ridge (log multiplier)", "lograte", FEATS, make_pipeline(StandardScaler(), Ridge(1.0))),
        Spec("Random Forest", "rate", FEATS,
             RandomForestRegressor(n_estimators=400, min_samples_leaf=5, random_state=0), "sqrt"),
        Spec("Gradient Boosting (Poisson)", "rate", FEATS, gbm(), "sqrt"),
    ]


def fit(spec: Spec, train: pd.DataFrame):
    if spec.kind.startswith("naive"):
        return None
    est = clone(spec.est)
    if "source" in train:
        train = train[train.source.isin(("reg",) + tuple(spec.extra))]
    X = train[spec.feats]
    w = train["base"] if spec.weight == "base" else np.sqrt(train["base"])
    if "is_subm" in train:
        w = w * np.where(train.is_subm == 1, SUBM_WEIGHT, 1.0)
    if spec.kind == "rate":   # Poisson rate with exposure = baseline (offset equivalent)
        kw = {f"{est.steps[-1][0]}__sample_weight": w} if hasattr(est, "steps") else {"sample_weight": w}
        est.fit(X, train[TARGET] / train["base"], **kw)
    else:
        est.fit(X, np.log((train[TARGET] + 0.5) / train["base"]),
                **{f"{est.steps[-1][0]}__sample_weight": np.sqrt(w)})
    return est


def predict(spec: Spec, est, df: pd.DataFrame) -> np.ndarray:
    if spec.kind == "naive_prev":
        return df["prev"].values.astype(float)
    if spec.kind == "naive_mean":
        return df["base3"].values.astype(float)
    if spec.kind == "naive_median":
        return df["base"].values.astype(float)
    m = est.predict(df[spec.feats])
    if spec.kind == "lograte":
        m = np.exp(m)
    return np.clip(m, 0, None) * df["base"].values


def backtest(panel: pd.DataFrame, cy: pd.DataFrame) -> pd.DataFrame:
    """Rolling origin: each test congress is predicted from earlier congresses only."""
    true_totals = cy.groupby("year")[TARGET].sum()
    out = []
    for spec in model_specs():
        for ty in TEST_YEARS:
            train = panel[panel.year < ty]
            test = panel[(panel.year == ty) & (panel.source == "reg")]
            est = fit(spec, train)
            p, a = predict(spec, est, test), test[TARGET].values
            share = p / p.sum() * a.sum()        # isolates host-allocation skill from year shocks
            out.append(dict(model=spec.name, test_year=ty, host=CONFERENCES[ty]["city"],
                            pred_total=p.sum(), true_total=true_totals[ty],
                            total_ape=abs(p.sum() - true_totals[ty]) / true_totals[ty],
                            country_wape=np.abs(p - a).sum() / a.sum(),
                            mix_wape=np.abs(share - a).sum() / a.sum(),
                            rank_corr=spearmanr(p, a).statistic))
    return pd.DataFrame(out)


def glm_effects(est, feats) -> dict:
    """Coefficients -> multiplicative effects a non-technical client can read."""
    if hasattr(est, "named_steps"):
        sc, glm = est.named_steps["standardscaler"], est.named_steps["poissonregressor"]
        b = dict(zip(feats, glm.coef_ / sc.scale_))
    else:
        b = dict(zip(feats, est.coef_))
    g = lambda k: b.get(k, 0.0)
    small = SMALL_REF - np.log(50)
    eff = {"doubling_distance": np.exp(g("log_dist_c") * np.log(2)),
           "host_country_large_member_base(>=2000)": np.exp(g("is_host_country")),
           "host_country_small_member_base(~50)": np.exp(g("is_host_country") + g("host_x_small") * small),
           "same_region_large_country": np.exp(g("same_region_x_onsite")),
           "same_region_small_country(~50)": np.exp(g("same_region_x_onsite") + g("region_x_small") * small),
           "hybrid_vs_in_person": np.exp(g("fmt_hybrid")),
           "virtual_vs_in_person": np.exp(g("fmt_virtual"))}
    if "visa_x_onsite" in b:
        eff["visa_required"] = np.exp(g("visa_x_onsite"))
    if "visa_lvl_c" in b:
        eff["visa_eta_vs_none"] = np.exp(g("visa_lvl_c"))
        eff["consular_visa_vs_none"] = np.exp(3 * g("visa_lvl_c"))
        eff["severe_visa_barrier_vs_none"] = np.exp(4 * g("visa_lvl_c"))
    if "stress" in b:
        eff["origin_country_crisis"] = np.exp(g("stress"))
    if "log_travel_c" in b:
        eff["travel_cost_+50%"] = np.exp(g("log_travel_c") * np.log(1.5))
    if "log_stay_c" in b:
        eff["hotel_and_meals_+50%"] = np.exp(g("log_stay_c") * np.log(1.5))
    if "tourism_c" in b:
        eff["tourism_rank_halved(e.g._40_to_20)"] = np.exp(g("tourism_c") * np.log(2))
    if "safety_c" in b:
        eff["safety_index_+10"] = np.exp(g("safety_c"))
    if "stops_c" in b:
        eff["one_extra_flight_connection"] = np.exp(g("stops_c"))
    if "advisory_c" in b:
        eff["own_govt_advisory_one_level_higher"] = np.exp(g("advisory_c"))
    if "safety_gap" in b:
        eff["host_one_point_less_stable_than_home"] = np.exp(g("safety_gap"))
    if "travel_x_lowinc" in b:
        lo = INCOME_REF - math.log(15000)
        eff["travel_cost_+50%_income_15k_ppp"] = np.exp((g("log_travel_c") + g("travel_x_lowinc") * lo)
                                                       * np.log(1.5))
    if "fx_shock" in b:
        eff["home_income_in_usd_-20%"] = np.exp(g("fx_shock") * np.log(0.8))
    if "tourism_x_far" in b:
        eff["tourism_rank_halved_for_10000km_trip"] = np.exp(
            (g("tourism_c") + g("tourism_x_far") * (math.log(10000) - math.log(5000))) * np.log(2))
    if "is_subm" in b:
        eff["submissions_vs_registrations_rows"] = np.exp(g("is_subm"))
    if "host_oxford_c" in b:
        eff["plus_10_oxford_points"] = np.exp(g("host_oxford_c"))
    return {k: round(float(v), 3) for k, v in eff.items()}


def rehost_check(spec: Spec, est, cy: pd.DataFrame, city_idx: pd.DataFrame) -> list[dict]:
    """Sanity check: re-host each past congress with today's baseline and compare with
    what it actually drew. Differences mostly reflect baseline growth since then
    (membership has grown since then), so expect the older congresses to come out higher."""
    base = baseline(cy, int(cy.year.max()) + 1)
    act = cy.groupby("year")[TARGET].sum()
    out = []
    for y in TRAIN_YEARS:
        meta = CONFERENCES[y]
        if meta["format"] == "virtual":
            continue
        df = build_rows(base, host_features(meta["city"], meta["format"], city_idx, y))
        p = float(predict(spec, est, df).sum())
        out.append(dict(year=y, city=meta["city"], format=meta["format"], actual=int(act[y]),
                        rehosted_today=round(p), ratio=round(p / act[y], 2)))
    return out


def forecast_range(spec: Spec, panel: pd.DataFrame, rolling_err: np.ndarray, q: float = 0.8) -> dict:
    """Range that would have covered ~80% of past tests: rolling-origin errors plus
    leave-one-host-out errors (each in-person / hybrid host predicted from all other congresses)."""
    loho = []
    for y in TRAIN_YEARS:
        if CONFERENCES[y]["format"] == "virtual":
            continue
        test = panel[(panel.year == y) & (panel.source == "reg")]
        p = predict(spec, fit(spec, panel[panel.year != y]), test)
        loho.append(abs(p.sum() - test[TARGET].sum()) / test[TARGET].sum())
    errs = np.concatenate([rolling_err, loho])
    return dict(pct=round(float(np.quantile(errs, q)), 3), coverage=q, n_tests=len(errs),
                basis=f"{q:.0%} of {len(errs)} past tests (4 rolling-origin + {len(loho)} "
                      f"leave-one-host-out) had a total error within this")


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    cy, city_idx = load_country_year(), load_city_index()
    panel = build_panel(cy, city_idx)
    print(f"Panel: {len(panel):,} country-congress rows; training congresses {TRAIN_YEARS}")
    bt = backtest(panel, cy)
    bt.to_csv(PROCESSED_DIR / "backtest_results.csv", index=False)
    summary = bt.groupby("model")[["total_ape", "country_wape", "mix_wape", "rank_corr"]].mean()
    # Select on both what LASA budgets for (total) and the US / Latin America mix.
    summary["score"] = (summary.total_ape + summary.mix_wape) / 2
    summary = summary.sort_values("score")
    summary.to_csv(PROCESSED_DIR / "model_comparison.csv")
    print("\nRolling-origin backtest, mean over test congresses 2023-2026 (lower is better,"
          " except rank_corr; score = mean of total_ape and mix_wape):")
    print(summary.round(3).to_string())
    print("\nTotal-forecast error by test congress:")
    print(bt.pivot(index="model", columns="test_year", values="total_ape").round(3).to_string())

    specs = {s.name: s for s in model_specs()}
    learned = [m for m in summary.index if not specs[m].kind.startswith("naive")]
    best = learned[0]
    explainer = "Constrained GLM + all factors"   # shows the effect of every factor
    final = {n: fit(specs[n], panel) for n in {best, explainer}}
    effects = glm_effects(final[explainer], specs[explainer].feats)
    rehost = rehost_check(specs[best], final[best], cy, city_idx)
    rng = forecast_range(specs[best], panel, bt[bt.model == best].total_ape.values)
    print(f"\nForecast range: +/-{rng['pct']:.0%} ({rng['basis']})")
    print("\nRe-host check (past congress with today's baseline vs. actual):")
    print(pd.DataFrame(rehost).to_string(index=False))
    meta = dict(best_model=best, explainer_model=explainer,
                backtest=summary.round(4).reset_index().to_dict(orient="records"),
                best_total_ape=float(summary.loc[best, "total_ape"]),
                best_mix_wape=float(summary.loc[best, "mix_wape"]),
                forecast_range=rng,
                train_years=TRAIN_YEARS, effects=effects, rehost_check=rehost,
                specs={n: dict(kind=specs[n].kind, feats=specs[n].feats) for n in final})
    joblib.dump({"models": final, "meta": meta}, MODEL_DIR / "registration_model.joblib")
    (MODEL_DIR / "model_card.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSelected for forecasting: {best}")
    print(f"Interpretable multipliers ({explainer}, all congresses):", json.dumps(effects, indent=1))


if __name__ == "__main__":
    main()
