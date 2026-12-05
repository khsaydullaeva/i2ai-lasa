"""Step 1 - clean the raw LASA files and produce privacy-safe aggregates.

Run:  python -m lasa.clean

Outputs
  data/private/members_clean.parquet   member-level, pseudonymised, git-ignored
  data/processed/country_year.csv      one row per conference year x member country
  data/processed/conference_summary.csv one row per conference
  data/processed/city_index.csv        one row per city with public attractiveness indices
  data/processed/data_quality_report.md every cleaning decision, with counts
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

from .config import (CITIES, CONFERENCES, COUNTRIES, COUNTRY_FIX, PRIVATE_DIR,
                     PROCESSED_DIR, RAW_CITY_INDEX, RAW_MEMBERS)

COLS = ["member_id", "year", "country", "submitted", "accepted", "rejected",
        "registered", "reg_amount"]


def _norm_country(x) -> str:
    s = re.sub(r"\s+", " ", str(x).strip().upper())
    return COUNTRY_FIX.get(s, s)


def _pseudonymise(member_id) -> str:
    """One-way hash so member numbers never leave the private folder."""
    return hashlib.sha256(f"lasa-salt::{member_id}".encode()).hexdigest()[:12]


def load_members(log: list[str]) -> pd.DataFrame:
    sheets = pd.read_excel(RAW_MEMBERS, sheet_name=None)
    frames = []
    for name, df in sheets.items():
        raw_cols = list(df.columns)
        df = df.iloc[:, :8].copy()                  # drop stray note columns (2020 sheet)
        df.columns = COLS                           # fixes ' Reg. Amount ' header spacing
        extra = [c for c in raw_cols[8:] if not str(c).startswith("Unnamed")]
        if extra:
            log.append(f"- `{name}`: dropped note column(s) {extra}.")
        n0 = len(df)
        df = df.dropna(subset=["member_id"])
        if len(df) < n0:
            log.append(f"- `{name}`: dropped {n0-len(df)} blank rows.")
        year = int(df["year"].mode()[0])
        bad_year = (df["year"] != year).sum()
        if bad_year:
            log.append(f"- `{name}`: {bad_year} rows had a year different from {year}; set to {year}.")
        df["year"] = year
        df["sheet"] = name
        frames.append(df)
    m = pd.concat(frames, ignore_index=True)

    raw_countries = m["country"].astype(str).str.strip().str.upper().nunique()
    m["country"] = m["country"].map(_norm_country)
    log.append(f"- Country names: {raw_countries} raw upper-cased spellings -> "
               f"{m['country'].nunique()} canonical countries "
               f"(case fixes + {len(COUNTRY_FIX)} spelling merges, e.g. 'UNITED STATED', "
               f"'THE NETHERLANDS', 'TURKIYE').")
    unknown = sorted(set(m["country"]) - set(COUNTRIES))
    if unknown:
        log.append(f"- Countries without region/coordinates (kept, region='Other'): {unknown}")

    for c in ["submitted", "accepted", "rejected", "registered"]:
        m[c] = pd.to_numeric(m[c], errors="coerce").fillna(0).astype(int)
    m["reg_amount"] = pd.to_numeric(m["reg_amount"], errors="coerce").fillna(0.0)
    m["registered"] = m["registered"].clip(0, 1)
    comp = ((m["registered"] == 1) & (m["reg_amount"] == 0)).sum()
    log.append(f"- {comp:,} registrations have amount 0 (fee waivers / comps). Kept as registered; "
               "`paid_registrations` counts only amount > 0.")
    m["paid"] = ((m["registered"] == 1) & (m["reg_amount"] > 0)).astype(int)
    m["member_id"] = m["member_id"].map(_pseudonymise)
    log.append("- Member numbers replaced with salted SHA-256 pseudonyms; member-level file "
               "stays in `data/private/` (git-ignored).")
    return m


def build_country_year(m: pd.DataFrame) -> pd.DataFrame:
    g = m.groupby(["year", "country"]).agg(
        members=("member_id", "size"),
        submitters=("submitted", lambda s: (s > 0).sum()),
        submissions=("submitted", "sum"),
        acceptances=("accepted", "sum"),
        registrations=("registered", "sum"),
        paid_registrations=("paid", "sum"),
        revenue=("reg_amount", "sum"),
    ).reset_index()
    g["region"] = g["country"].map(lambda c: COUNTRIES.get(c, ("Other",))[0])
    meta = pd.DataFrame.from_dict(CONFERENCES, orient="index")
    meta.index.name = "year"
    meta = meta.reset_index().rename(columns={"city": "host_city", "country": "host_country"})
    g = g.merge(meta[["year", "host_city", "host_country", "format"]], on="year")
    g["avg_fee_paid"] = np.where(g["paid_registrations"] > 0,
                                 g["revenue"] / g["paid_registrations"].replace(0, np.nan), np.nan)
    return g


SMALL_CELL = 5


def protect_small_fees(cy: pd.DataFrame) -> pd.DataFrame:
    """For countries with 1-4 paying registrants, the country's revenue and average fee would
    reveal what those few people paid (with one payer, it IS their fee). In the shared file their
    revenue becomes paid x the region's average fee for that congress and avg_fee_paid is blank.
    Counts are kept because the model needs them. Run AFTER the conference summary is built,
    so congress totals stay exact."""
    cy = cy.copy()
    reg = cy.groupby(["year", "region"]).agg(rev=("revenue", "sum"), paid=("paid_registrations", "sum"))
    reg_fee = (reg.rev / reg.paid.replace(0, np.nan))
    small = (cy.paid_registrations > 0) & (cy.paid_registrations < SMALL_CELL)
    fee = pd.Series(list(zip(cy.year, cy.region)), index=cy.index).map(reg_fee)
    cy.loc[small, "revenue"] = (cy.loc[small, "paid_registrations"] * fee[small]).round(2)
    cy.loc[small, "avg_fee_paid"] = np.nan
    return cy


def build_conference_summary(cy: pd.DataFrame) -> pd.DataFrame:
    s = cy.groupby(["year", "host_city", "host_country", "format"], dropna=False).agg(
        members_in_file=("members", "sum"), countries=("country", "nunique"),
        submissions=("submissions", "sum"), acceptances=("acceptances", "sum"),
        registrations=("registrations", "sum"), paid_registrations=("paid_registrations", "sum"),
        revenue=("revenue", "sum")).reset_index()
    s["acceptance_rate"] = s["acceptances"] / s["submissions"]
    s["registration_rate"] = s["registrations"] / s["members_in_file"]
    s["avg_fee_paid"] = s["revenue"] / s["paid_registrations"]
    for reg in ["North America", "Latin America", "Europe"]:
        r = cy[cy.region == reg].groupby("year")["registrations"].sum()
        s[f"share_{reg.split()[0].lower()}"] = s["year"].map(r) / s["registrations"]
    host = cy[cy.country == cy.host_country].set_index("year")["registrations"]
    s["host_country_share"] = s["year"].map(host).fillna(0) / s["registrations"]
    s["disrupted"] = s["year"].map(lambda y: CONFERENCES[y].get("disrupted", False))
    return s


def build_city_index() -> pd.DataFrame:
    reg = pd.read_excel(RAW_CITY_INDEX, sheet_name="Major-city register", header=6)
    reg = reg.rename(columns={"City / destination": "city_raw", "Country / territory": "country_raw",
                              "Euromonitor 2025 rank": "euromonitor_rank",
                              "Yanolja 2026 verified rank": "yanolja_rank",
                              "Resonance world 2026 rank": "resonance_rank",
                              "Oxford 2026 global rank": "oxford_rank",
                              "Oxford overall / 100": "oxford_overall"})
    urb = pd.read_excel(RAW_CITY_INDEX, sheet_name="Urban conditions", header=6)
    urb = urb.rename(columns={"City / metro": "city_raw", "Economics / 100": "oxford_economics",
                              "Quality of life / 100": "oxford_quality_of_life",
                              "Governance / 100": "oxford_governance"})
    lookup = {"Bogota": "Bogotá", "Sao Paulo": "São Paulo", "Washington DC": "Washington, D.C.", "Montreal": "Montréal",
              "Mexico City": "Mexico City", "Salvador": "Salvador"}
    rows = []
    for city, (ctry, region, lat, lon) in CITIES.items():
        key = lookup.get(city, city)
        r = reg[reg.city_raw.astype(str).str.strip().str.lower() == key.lower()]
        u = urb[urb.city_raw.astype(str).str.strip().str.lower() == key.lower()]
        row = dict(city=city, country=ctry, region=region, lat=lat, lon=lon)
        for c in ["euromonitor_rank", "yanolja_rank", "resonance_rank", "oxford_rank", "oxford_overall"]:
            v = pd.to_numeric(r[c], errors="coerce").dropna() if len(r) else pd.Series(dtype=float)
            row[c] = float(v.iloc[0]) if len(v) else np.nan
        for c in ["oxford_economics", "oxford_quality_of_life", "oxford_governance"]:
            v = pd.to_numeric(u[c], errors="coerce").dropna() if len(u) else pd.Series(dtype=float)
            row[c] = float(v.iloc[0]) if len(v) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    log: list[str] = []
    m = load_members(log)
    m.to_parquet(PRIVATE_DIR / "members_clean.parquet", index=False)
    cy = build_country_year(m)
    cs = build_conference_summary(cy)            # exact totals, before small fees are protected
    cs.to_csv(PROCESSED_DIR / "conference_summary.csv", index=False)
    cy = protect_small_fees(cy)
    cy.to_csv(PROCESSED_DIR / "country_year.csv", index=False)
    ci = build_city_index()
    ci.to_csv(PROCESSED_DIR / "city_index.csv", index=False)
    missing = ci[ci.oxford_overall.isna()].city.tolist()
    log.append(f"- City index: matched {ci.oxford_overall.notna().sum()}/{len(ci)} cities to Oxford "
               f"Economics 2026; missing: {missing or 'none'} (left blank, never imputed as zero).")
    log.append("- Sheet `Vitual - 2021` (typo) and both virtual years carry no host city; "
               "2020 (Guadalajara) switched to virtual at short notice and is flagged `disrupted` "
               "and excluded from model training.")
    report = ["# Data quality report", "", f"Member-year rows: {len(m):,}  |  "
              f"conference years: {m.year.nunique()}  |  countries: {m.country.nunique()}", "",
              "## Cleaning decisions", *log]
    (PROCESSED_DIR / "data_quality_report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print("\nConference summary:\n", cs[["year", "host_city", "format", "submissions",
          "acceptances", "registrations", "paid_registrations", "revenue"]].to_string(index=False))


if __name__ == "__main__":
    main()
