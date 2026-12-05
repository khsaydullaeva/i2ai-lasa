"""Team-researched host-city factors: participant trip cost, safety, tourism, origin stress.

These are computed by us for every city (data/external/city_factors.csv + the
client's tourism index), so the model can weigh cost, tourism appeal and safety
for any candidate without organizer/bid inputs.
"""
from __future__ import annotations

import math
from functools import lru_cache

import pandas as pd

from .config import ROOT

EXTERNAL_DIR = ROOT / "data" / "external"
NIGHTS = DAYS = 4                 # a 4-day congress

# US members are spread out (weighted toward the Northeast), not at one centroid.
US_HUBS = [(40.71, -74.01, .30), (38.91, -77.04, .15), (41.88, -87.63, .15),
           (34.05, -118.24, .20), (25.76, -80.19, .10), (30.27, -97.74, .10)]

# Origin-country political / economic stress (pilot doc Table 1, factors 3.1-3.2),
# by congress year. Assumptions to review with LASA.
ORIGIN_STRESS = {
    "CUBA": range(2024, 2040),       # economic crisis, blackouts, flight cuts
    "ARGENTINA": range(2019, 2040),  # peso crises, university budget cuts
    "VENEZUELA": range(2017, 2040),
}


@lru_cache(maxsize=1)
def city_factors() -> pd.DataFrame:
    return pd.read_csv(EXTERNAL_DIR / "city_factors.csv").set_index("city")


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2 + math.cos(lat1 * p) * math.cos(lat2 * p)
         * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(a))


def member_distance_km(country: str, lat0, lon0, lat, lon) -> float:
    if country == "UNITED STATES":
        return sum(w * haversine_km(a, b, lat, lon) for a, b, w in US_HUBS)
    if lat0 is None or (isinstance(lat0, float) and math.isnan(lat0)):
        return 8000.0
    return haversine_km(lat0, lon0, lat, lon)


def airfare_usd(km: float, hub_tier: int) -> float:
    """Round-trip economy estimate (see data/external/SOURCES.md)."""
    if km < 150:
        return 0.0
    return (180 + 0.085 * km) * (1.20 if hub_tier <= 1 else 1.0)


def stressed(country: str, year: int) -> int:
    return int(year in ORIGIN_STRESS.get(country, ()))


# ---------------------------------------------------------------------------
# Public data that varies by member country (built by lasa.public_data):
# World Bank income / currency / stability, OpenFlights stops, travel advisories.
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _economy() -> pd.DataFrame:
    e = pd.read_csv(EXTERNAL_DIR / "country_economy.csv")
    e = e.set_index(["country", "year"]).sort_index()
    return e.groupby(level=0).ffill()


def _eco(country: str, year: int, col: str) -> float:
    """Latest value published before the congress year (data for year-1 or earlier)."""
    e = _economy()
    if country not in e.index.get_level_values(0):
        return float("nan")
    s = e.loc[country, col]
    s = s[(s.index <= year - 1)].dropna()
    return float(s.iloc[-1]) if len(s) else float("nan")


def income_ppp(country: str, year: int) -> float:
    return _eco(country, year, "gdp_pc_ppp")


def stability(country: str, year: int) -> float:
    return _eco(country, year, "stability")


def currency_shock(country: str, year: int) -> float:
    """log US$ GDP per head in the year before the congress vs. the 3 years before that.
    Negative = members' income in dollars just fell (peso crashes, recessions)."""
    e = _economy()
    if country not in e.index.get_level_values(0):
        return 0.0
    s = e.loc[country, "gdp_pc_usd"].dropna()
    now, prev = s[s.index <= year - 1], s[(s.index >= year - 4) & (s.index <= year - 2)]
    if not len(now) or not len(prev):
        return 0.0
    return float(math.log(now.iloc[-1]) - math.log(prev.mean()))


@lru_cache(maxsize=1)
def _stops() -> dict:
    s = pd.read_csv(EXTERNAL_DIR / "flight_stops.csv")
    return {(c, k): v for c, k, v in zip(s.country, s.city, s.stops)}


def flight_stops(country: str, city: str) -> float:
    """Fewest connections on scheduled flights from the member country's hub (US: 6 hubs)."""
    return _stops().get((country, city), 2.0)


@lru_cache(maxsize=1)
def _advisories() -> pd.DataFrame:
    return pd.read_csv(EXTERNAL_DIR / "travel_advisories.csv")


def advisory_level(origin: str, city: str, host_country: str, year: int) -> int:
    """Origin government's advisory level (1 normal .. 4 do not travel); 1 when none published.
    A city-specific entry (e.g. Guadalajara/Jalisco) overrides the country level."""
    a = _advisories()
    a = a[(a.origin == origin) & (a.year_from <= year) & (a.year_to >= year)]
    for key in (city, host_country):
        m = a[a.host == key]
        if len(m):
            return int(m.level.max())
    return 1
