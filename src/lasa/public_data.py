"""Build the public, team-researched factor tables in data/external/ from raw downloads.

Inputs (download once into any folder, then run
``PYTHONPATH=src python -m lasa.public_data <download_dir>``):
  routes.dat, airports.dat  OpenFlights route + airport database
                            https://github.com/jpatokal/openflights (data/)
  gdp.json                  World Bank NY.GDP.PCAP.CD   (GDP per capita, current US$)
  gdpppp.json               World Bank NY.GDP.PCAP.PP.CD (GDP per capita, PPP)
  wgi_pv.json               World Bank WGI GOV_WGI_PV.EST (Political stability and
                            absence of violence, source=3)

Outputs (small, public, committed):
  data/external/country_economy.csv   member/host country x year: GDP pc (US$, PPP), stability
  data/external/flight_stops.csv      member country x city: fewest stops on scheduled routes
"""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import pandas as pd

from .config import CITIES, COUNTRIES
from .factors import EXTERNAL_DIR, US_HUBS, haversine_km

WB_NAME = {  # canonical LASA country -> World Bank name (upper case)
    "BAHAMAS": "BAHAMAS, THE", "CZECH REPUBLIC": "CZECHIA", "EAST TIMOR": "TIMOR-LESTE",
    "EGYPT": "EGYPT, ARAB REP.", "HONG KONG": "HONG KONG SAR, CHINA", "RUSSIA": "RUSSIAN FEDERATION",
    "SOUTH KOREA": "KOREA, REP.", "TURKEY": "TURKIYE", "VENEZUELA": "VENEZUELA, RB",
    "VIETNAM": "VIET NAM",
    # overseas departments use France's figures
    "FRENCH GUIANA": "FRANCE", "MARTINIQUE": "FRANCE", "REUNION": "FRANCE",
}
AIRPORT_RADIUS_KM = 80


def _wb(path: Path, col: str) -> pd.DataFrame:
    rows = json.loads(path.read_text())[1]
    return pd.DataFrame([dict(wb_name=r["country"]["value"].upper(), year=int(r["date"]),
                              **{col: r["value"]}) for r in rows])


def build_economy(dl: Path) -> pd.DataFrame:
    df = _wb(dl / "gdp.json", "gdp_pc_usd")
    for f, c in [("gdpppp.json", "gdp_pc_ppp"), ("wgi_pv.json", "stability")]:
        df = df.merge(_wb(dl / f, c), on=["wb_name", "year"], how="outer")
    countries = sorted(set(COUNTRIES) | {v[0] for v in CITIES.values()})
    out = []
    for c in countries:
        sub = df[df.wb_name == WB_NAME.get(c, c)].copy()
        if sub.empty:
            continue                       # e.g. Taiwan: not covered by the World Bank
        sub.insert(0, "country", c)
        out.append(sub.drop(columns="wb_name"))
    eco = pd.concat(out).sort_values(["country", "year"])
    eco = eco[eco.year >= 2012]
    return eco.round({"gdp_pc_usd": 0, "gdp_pc_ppp": 0, "stability": 3})


def build_stops(dl: Path) -> pd.DataFrame:
    ap = pd.read_csv(dl / "airports.dat", header=None, usecols=[4, 6, 7], names=["iata", "lat", "lon"])
    ap = ap[ap.iata.str.fullmatch(r"[A-Z]{3}", na=False)].drop_duplicates("iata")
    rt = pd.read_csv(dl / "routes.dat", header=None, usecols=[2, 4, 7], names=["src", "dst", "stops"])
    rt = rt[rt.stops == 0]
    adj: dict[str, set] = {}
    for s, d in zip(rt.src, rt.dst):
        adj.setdefault(s, set()).add(d)
        adj.setdefault(d, set()).add(s)
    ap = ap[ap.iata.isin(adj)]
    # Only airports with a real schedule (>= 10 destinations) count as a city's airport
    ap = ap[ap.iata.map(lambda a: len(adj[a])) >= 10]

    def near(lat, lon):
        return [a for a, la, lo in zip(ap.iata, ap.lat, ap.lon)
                if haversine_km(lat, lon, la, lo) <= AIRPORT_RADIUS_KM]

    def hops_from(sources) -> dict:
        dist = {a: 0 for a in sources}
        q = deque(sources)
        while q:
            a = q.popleft()
            if dist[a] >= 3:
                continue
            for b in adj.get(a, ()):
                if b not in dist:
                    dist[b] = dist[a] + 1
                    q.append(b)
        return dist

    rows = []
    for city, (_, _, lat, lon) in CITIES.items():
        dest = near(lat, lon)
        dist = hops_from(dest)
        stop = lambda aps: min((dist.get(a, 4) for a in aps), default=4) - 1   # flights - 1
        for c, (_, clat, clon) in COUNTRIES.items():
            if c == "UNITED STATES":
                s = sum(w * stop(near(a, b)) for a, b, w in US_HUBS)
                nonstop = sum(w * (stop(near(a, b)) <= 0) for a, b, w in US_HUBS)
            else:
                origin = near(clat, clon)
                s = stop(origin) if origin else 2.0
                nonstop = float(s <= 0)
            rows.append(dict(country=c, city=city, stops=round(max(s, 0), 2),
                             nonstop_share=round(nonstop, 2),
                             n_city_airports=len(dest)))
    return pd.DataFrame(rows)


def main(dl: str) -> None:
    dl = Path(dl)
    eco = build_economy(dl)
    eco.to_csv(EXTERNAL_DIR / "country_economy.csv", index=False)
    stops = build_stops(dl)
    stops.to_csv(EXTERNAL_DIR / "flight_stops.csv", index=False)
    print(f"country_economy.csv: {eco.country.nunique()} countries x {eco.year.nunique()} years")
    print(f"flight_stops.csv: {len(stops)} country-city pairs")
    print(stops.pivot(index="country", columns="city", values="stops")
          .loc[["UNITED STATES", "MEXICO", "BRAZIL", "ARGENTINA", "CHILE", "COLOMBIA",
                "UNITED KINGDOM", "GERMANY", "CUBA"],
               ["Lima", "Barcelona", "Boston", "Vancouver", "Bogota", "San Francisco",
                "Paris", "Mexico City", "Santiago", "Salvador", "Lisbon"]].to_string())


if __name__ == "__main__":
    main(sys.argv[1])
