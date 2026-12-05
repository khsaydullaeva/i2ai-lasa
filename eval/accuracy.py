"""Forecast-accuracy evaluation (no future data needed).

Three checks on top of the rolling-origin backtest in lasa.model:

1. Nested selection. The headline backtest picks the best of ~17 model variants on the same
   4 test congresses it reports, which flatters the winner. Here, for each test congress, the
   model is chosen using only congresses *before* it, then scored on it. This is the error
   to expect from the whole procedure ("try variants, keep the best"), not just the winner.
2. Leave-one-host-out. Each in-person / hybrid host is predicted from all other congresses
   (earlier and later). Less realistic in time, but 6 test hosts instead of 4.
3. Range coverage. How often the actual total falls inside the published +/- range.

    PYTHONPATH=src python eval/accuracy.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from lasa import model as M  # noqa: E402
from lasa.config import CONFERENCES, MODEL_DIR  # noqa: E402

# Every usable congress after the first can be a validation year for nested selection
# (virtual years included: they still test the baseline and the format effects).
POOL_YEARS = [y for y in M.TRAIN_YEARS if y > min(M.TRAIN_YEARS)]
ONSITE_YEARS = [y for y in M.TRAIN_YEARS if CONFERENCES[y]["format"] != "virtual"]


def _metrics(p: np.ndarray, a: np.ndarray) -> dict:
    share = p / p.sum() * a.sum()
    return dict(pred_total=p.sum(), true_total=a.sum(),
                total_ape=abs(p.sum() - a.sum()) / a.sum(),
                mix_wape=np.abs(share - a).sum() / a.sum())


def score(m: dict) -> float:
    return (m["total_ape"] + m["mix_wape"]) / 2


def evaluate(panel: pd.DataFrame, specs: list, years: list, leave_one_out: bool) -> pd.DataFrame:
    rows = []
    for spec in specs:
        for ty in years:
            train = panel[panel.year != ty] if leave_one_out else panel[panel.year < ty]
            test = panel[(panel.year == ty) & (panel.source == "reg")]
            p = M.predict(spec, M.fit(spec, train), test)
            rows.append(dict(model=spec.name, year=ty, host=CONFERENCES[ty]["city"],
                             **_metrics(p, test[M.TARGET].values)))
    df = pd.DataFrame(rows)
    df["score"] = (df.total_ape + df.mix_wape) / 2
    return df


def nested(rolling: pd.DataFrame, learned_only: bool = True, val_from: int = min(POOL_YEARS)) -> pd.DataFrame:
    """For each test year pick the model with the best mean score on earlier validation years
    (>= val_from). learned_only mirrors lasa.model.main, which never ships a naive model."""
    out = []
    if learned_only:
        rolling = rolling[~rolling.model.str.startswith("Naive")]
    for ty in M.TEST_YEARS:
        past = rolling[(rolling.year < ty) & (rolling.year >= val_from)].groupby("model").score.mean()
        if past.empty:
            continue
        pick = past.idxmin()
        r = rolling[(rolling.model == pick) & (rolling.year == ty)].iloc[0]
        out.append(dict(year=ty, host=r.host, chosen_using=f"{val_from}-{ty - 1}",
                        chosen_model=pick, total_ape=r.total_ape, mix_wape=r.mix_wape))
    return pd.DataFrame(out)


ACC_PATH = MODEL_DIR / "accuracy_eval.json"


def year_shocks(panel: pd.DataFrame) -> list[dict]:
    """Actual paid registrations / sum of country baselines, per congress: the year-wide swing
    that no host factor explains well."""
    reg = panel[panel.source == "reg"]
    g = reg.groupby("year").agg(actual=(M.TARGET, "sum"), baseline=("base", "sum"))
    return [dict(year=int(y), host=CONFERENCES[y]["city"], format=CONFERENCES[y]["format"],
                 actual=int(r.actual), baseline=round(float(r.baseline)),
                 ratio=round(float(r.actual / r.baseline), 3)) for y, r in g.iterrows()]


def compute(save: bool = True) -> dict:
    """Run every accuracy check and return (and save) a JSON-ready summary."""
    cy, ci = M.load_country_year(), M.load_city_index()
    panel = M.build_panel(cy, ci)
    specs = M.model_specs()
    meta = pd.read_json(MODEL_DIR / "model_card.json", typ="series")
    sel = meta["best_model"]
    rng = meta.get("forecast_range")
    err = float(rng["pct"]) if isinstance(rng, dict) else float(meta["best_total_ape"])
    naive_name = f"Naive: {M.BASE_N}-congress median"
    key = list(dict.fromkeys([sel, "Constrained GLM + visa + trip cost", "Poisson GLM",
                              naive_name, "Naive: 3-congress average"]))

    rolling = evaluate(panel, specs, POOL_YEARS, leave_one_out=False)
    nest = nested(rolling, val_from=min(M.TEST_YEARS))        # validate on real hosts only
    nest_early = nested(rolling)                               # also uses 2019, 2021, 2022
    nest_all = nested(rolling, learned_only=False)
    loho = evaluate(panel, [s for s in specs if s.name in key], ONSITE_YEARS, leave_one_out=True)

    test = rolling[rolling.year.isin(M.TEST_YEARS)]
    head = test.groupby("model")[["total_ape", "mix_wape"]].mean()
    roll_sel = test[test.model == sel]
    loho_sel = loho[loho.model == sel]
    tests = ([dict(kind="rolling", year=int(r.year), host=r.host, error=float(r.total_ape),
                   pred=float(r.pred_total), actual=float(r.true_total)) for r in roll_sel.itertuples()]
             + [dict(kind="leave-one-host-out", year=int(r.year), host=r.host, error=float(r.total_ape),
                     pred=float(r.pred_total), actual=float(r.true_total)) for r in loho_sel.itertuples()])
    errs = np.array([x["error"] for x in tests])
    same = rolling.year.isin(nest.year)
    res = dict(
        model=sel, range_pct=err, base_n=M.BASE_N,
        published=dict(total=float(head.loc[sel, "total_ape"]), mix=float(head.loc[sel, "mix_wape"]),
                       years=M.TEST_YEARS),
        nested=dict(rows=nest.to_dict(orient="records"), total=float(nest.total_ape.mean()),
                    mix=float(nest.mix_wape.mean()),
                    published_same_years=float(rolling[(rolling.model == sel) & same].total_ape.mean()),
                    naive_same_years=float(rolling[(rolling.model == naive_name) & same].total_ape.mean()),
                    early_total=float(nest_early.total_ape.mean()), early_mix=float(nest_early.mix_wape.mean()),
                    naive_allowed_total=float(nest_all.total_ape.mean()),
                    naive_allowed_mix=float(nest_all.mix_wape.mean())),
        loho=dict(rows=loho[["model", "year", "host", "total_ape", "mix_wape", "pred_total", "true_total"]]
                  .to_dict(orient="records"),
                  means={m: dict(total=float(r.total_ape), mix=float(r.mix_wape))
                         for m, r in loho.groupby("model")[["total_ape", "mix_wape"]].mean().iterrows()}),
        coverage=dict(tests=tests, inside=int((errs <= err).sum()), n=len(tests),
                      old_pct=float(meta["best_total_ape"]),
                      inside_old=int((errs <= float(meta["best_total_ape"])).sum()),
                      q80=float(np.quantile(errs, 0.8))),
        naive_published=float(head.loc[naive_name, "total_ape"]), naive_name=naive_name,
        year_shocks=year_shocks(panel),
    )
    if save:
        ACC_PATH.write_text(json.dumps(res, indent=1, default=float))
    return res


def accuracy() -> list[str]:
    r = compute()
    sel, err, nest = r["model"], r["range_pct"], r["nested"]
    out = ["## C. Forecast accuracy", "",
           "Rolling-origin backtest: each congress is forecast from earlier congresses only. "
           "Total = error in the congress total; mix = error in the country split after rescaling to "
           "the true total.", ""]
    out += [f"**C1. Selected model, as published:** {sel}: total {r['published']['total']:.1%}, "
            f"mix {r['published']['mix']:.1%} (2023-2026). Optimistic, because the model was "
            f"chosen on these same years.", ""]
    out += ["**C2. Nested selection** (model chosen only from earlier 2023+ congresses, then scored; "
            "2023 has no earlier validation host, so it is skipped):", "",
            "| test congress | chosen using | chosen model | total error | mix error |", "|---|---|---|---|---|"]
    for x in nest["rows"]:
        out.append(f"| {x['year']} {x['host']} | {x['chosen_using']} | {x['chosen_model']} | "
                   f"{x['total_ape']:.1%} | {x['mix_wape']:.1%} |")
    out += [f"| **mean** | | | **{nest['total']:.1%}** | **{nest['mix']:.1%}** |", "",
            "This is the honest estimate of the selection procedure's error (choosing among learned "
            "models, as `lasa.model` does). Same congresses, published selected model: "
            f"{nest['published_same_years']:.1%} total. "
            "Variants that also validate on 2019 (trained on 2018 alone) and virtual 2021-22 choose "
            "models that only work with tiny training sets: "
            f"{nest['early_total']:.1%} total / {nest['early_mix']:.1%} mix "
            f"(learned models), {nest['naive_allowed_total']:.1%} / {nest['naive_allowed_mix']:.1%} "
            "(naive allowed).", ""]
    loho = pd.DataFrame(r["loho"]["rows"])
    piv = loho.pivot(index="model", columns="year", values="total_ape")
    out += ["**C3. Leave-one-host-out** (total error; each host predicted from all other congresses):", "",
            "| model | " + " | ".join(f"{y} {CONFERENCES[y]['city']}" for y in piv.columns) + " | mean total | mean mix |",
            "|---|" + "---|" * (len(piv.columns) + 2)]
    for m, row in piv.iterrows():
        mm = r["loho"]["means"][m]
        out.append(f"| {m} | " + " | ".join(f"{v:.1%}" for v in row) + f" | {mm['total']:.1%} | {mm['mix']:.1%} |")
    out.append("")
    c = r["coverage"]
    out += [f"**C4. Range coverage.** The app shows forecast +/-{err:.1%}. Actual totals fell inside it in "
            f"{c['inside']}/{c['n']} past tests (the earlier +/-{c['old_pct']:.1%} range: {c['inside_old']}/{c['n']}). "
            f"Errors: " + ", ".join(f"{x['error']:.0%}" for x in sorted(c["tests"], key=lambda x: x["error"])) + ".", ""]
    ok = nest["total"] < nest["naive_same_years"]
    out += [f"**C5. Beats the naive baseline after honest selection:** {'yes' if ok else 'NO'} "
            f"(nested {nest['total']:.1%} vs. {r['naive_name']} {nest['naive_same_years']:.1%} on the same "
            "congresses).", ""]
    return out


if __name__ == "__main__":
    print("\n".join(accuracy()))
