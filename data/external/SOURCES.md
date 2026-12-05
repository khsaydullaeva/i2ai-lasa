# Team-researched city factors (not organizer inputs)

These values let the model consider participant cost and safety for **any** candidate
city without waiting for a bid. They are planning estimates, so replace them with better
data when it becomes available. Tourism rank comes from the client's
`City_Attractiveness_and_Tourism_Indexes_2026.xlsx` (Euromonitor 2025), already in
`data/processed/city_index.csv`.

| Column | Meaning | Source / method | Confidence |
|---|---|---|---|
| `hotel_4star_usd` | 4-star nightly rate, late May/June | Anchored on 2025 ADR reports: Cushman & Wakefield/STR Spain (Barcelona ~€186, Madrid ~€178), Whitebridge LAC Hotels Monitor 2026 (Bogotá ~€176, Mexico City ~€242, Santiago ~€247, Lima-Miraflores ~€137), Lighthouse LatAm 2025 (Buenos Aires ~$141); typical convention-season rates for US/Canada/UK | Medium (±20%) |
| `hotel_budget_usd` | 2-3 star / student lodging  | ~half of 4-star rate | Low-medium |
| `per_diem_usd` | Daily meals outside the venue  | Local price levels | Low-medium |
| `safety_index` | 0-100, higher = safer | Approximate Numbeo Safety Index 2025-26 | Medium |
| `airport_hub_tier` | 3 major intercontinental hub · 2 good international links · 1 few nonstop international routes | Team judgement from route maps | Medium |

**Airfare** is estimated in `src/lasa/factors.py`: round trip = `180 + 0.085 × km`, +20% for
non-hub airports. This is calibrated to typical published fares (Miami–Mexico City ~$400,
New York–Paris ~$800, Buenos Aires–Madrid ~$1,250). US members are placed at a weighted
mix of six US hubs instead of one centroid. Upgrade path: Amadeus / Google Flights quotes
for the main departure hubs.

**Visa levels** (`src/lasa/visa.py::visa_level`) are graded 0-4 and vary by year. They follow
policy changes verified in November 2026:
- US Proclamation 10998 (2026: partial suspension for Cuba and Venezuela, among others)
- US B1/B2 wait times (e.g. Bogotá ~7-8 months in 2026)
- Canada's visa for Mexicans (Feb 2024)
- Brazil's e-visa for US/Canada/Australia (Apr 2025)
- Mexico's visa / SAE for Brazilians (2021 / Feb 2026)
- ETIAS, expected from 2027

The model treats the post-May-2025 US changes as applying from 2026, so the 2025 backtest
congress is not scored with hindsight.

## Public factors that vary by member country

Built by `PYTHONPATH=src python -m lasa.public_data <download_dir>` from the raw downloads below. Only the
derived tables are committed.

| File | Content | Source | Notes |
|---|---|---|---|
| `country_economy.csv` | GDP per head (current US$ and PPP), political stability, 2012–2025 | World Bank API: `NY.GDP.PCAP.CD`, `NY.GDP.PCAP.PP.CD`, WGI `GOV_WGI_PV.EST` (source 3) | Overseas departments use France; Taiwan is not covered (fallback values in `model.py`) |
| `flight_stops.csv` | Fewest connections from each member country's hub (US: 6 hubs, weighted) to each city | OpenFlights `routes.dat` / `airports.dat` (github.com/jpatokal/openflights) | Route snapshot from about 2014; airports within 80 km with ≥10 destinations |
| `travel_advisories.csv` | Member's own government advisory level (1–4) by host and year | US State Dept levels (travel.state.gov; davemanuel.com tracker for "in place since" dates); Global Affairs Canada; March 2025 updated US entry advice from Germany, UK, Denmark, Finland, Ireland, Netherlands and Canada (press coverage, e.g. NPR, Global News) | Hand-compiled; `confidence` column per row. Levels before 2018 mapped to the closest new level |

Model use: a feature is read only from data published **before** the congress year (e.g. 2025 congress uses 2024
GDP), so the backtest is not scored with hindsight.
