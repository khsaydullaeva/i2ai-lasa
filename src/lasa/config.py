"""Paths, reference tables and constants shared across the LASA pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = Path(
    __import__("os").environ.get("LASA_RAW_DIR", ROOT.parent / "LASA Data")
)  # raw client files live OUTSIDE the repo
RAW_MEMBERS = RAW_DIR / "LASA2017 - LASA2026.xlsx"
RAW_CONGRESSES = RAW_DIR / "1968-2031-2-LASACongresses.xlsx"
RAW_CITY_INDEX = RAW_DIR / "City_Attractiveness_and_Tourism_Indexes_2026.xlsx"

PRIVATE_DIR = ROOT / "data" / "private"      # member-level, git-ignored
PROCESSED_DIR = ROOT / "data" / "processed"  # aggregates only
MODEL_DIR = ROOT / "models"

SMALL_CELL = 5  # counts below this are suppressed in any agent-facing output

# ---------------------------------------------------------------------------
# Conferences covered by the member file (sheet name -> metadata)
# format: in_person / hybrid / virtual.  2020 switched to virtual at short
# notice (note inside the sheet) -> flagged as disrupted, excluded from training.
# ---------------------------------------------------------------------------
CONFERENCES = {
    2017: dict(city="Lima", country="PERU", format="in_person"),
    2018: dict(city="Barcelona", country="SPAIN", format="in_person"),
    2019: dict(city="Boston", country="UNITED STATES", format="in_person"),
    2020: dict(city="Guadalajara", country="MEXICO", format="virtual", disrupted=True),
    2021: dict(city="Virtual", country=None, format="virtual"),
    2022: dict(city="Virtual", country=None, format="virtual"),
    2023: dict(city="Vancouver", country="CANADA", format="hybrid"),
    2024: dict(city="Bogota", country="COLOMBIA", format="hybrid"),
    2025: dict(city="San Francisco", country="UNITED STATES", format="hybrid"),
    2026: dict(city="Paris", country="FRANCE", format="in_person"),
}

# Host / candidate cities: (country, region, lat, lon)
CITIES = {
    # historical hosts
    "Lima": ("PERU", "Latin America", -12.05, -77.04),
    "Barcelona": ("SPAIN", "Europe", 41.39, 2.17),
    "Boston": ("UNITED STATES", "North America", 42.36, -71.06),
    "Guadalajara": ("MEXICO", "Latin America", 20.67, -103.35),
    "Vancouver": ("CANADA", "North America", 49.28, -123.12),
    "Bogota": ("COLOMBIA", "Latin America", 4.71, -74.07),
    "San Francisco": ("UNITED STATES", "North America", 37.77, -122.42),
    "Paris": ("FRANCE", "Europe", 48.86, 2.35),
    # announced future host
    "Mexico City": ("MEXICO", "Latin America", 19.43, -99.13),
    # cities for what-if exploration
    "Santiago": ("CHILE", "Latin America", -33.45, -70.67),
    "Salvador": ("BRAZIL", "Latin America", -12.97, -38.50),
    "Madrid": ("SPAIN", "Europe", 40.42, -3.70),
    "Berlin": ("GERMANY", "Europe", 52.52, 13.40),
    "Rome": ("ITALY", "Europe", 41.90, 12.50),
    "Lisbon": ("PORTUGAL", "Europe", 38.72, -9.14),
    "Athens": ("GREECE", "Europe", 37.98, 23.73),
    "New York City": ("UNITED STATES", "North America", 40.71, -74.01),
    "Washington DC": ("UNITED STATES", "North America", 38.90, -77.04),
    "Miami": ("UNITED STATES", "North America", 25.76, -80.19),
    "Chicago": ("UNITED STATES", "North America", 41.88, -87.63),
    "Toronto": ("CANADA", "North America", 43.65, -79.38),
    "Montreal": ("CANADA", "North America", 45.50, -73.57),
    "Buenos Aires": ("ARGENTINA", "Latin America", -34.60, -58.38),
    "Sao Paulo": ("BRAZIL", "Latin America", -23.55, -46.63),
    "Rio de Janeiro": ("BRAZIL", "Latin America", -22.91, -43.17),
    "Quito": ("ECUADOR", "Latin America", -0.18, -78.47),
    "Montevideo": ("URUGUAY", "Latin America", -34.90, -56.16),
    "San Juan": ("PUERTO RICO", "Latin America", 18.47, -66.11),
    "Cartagena": ("COLOMBIA", "Latin America", 10.39, -75.51),
    "London": ("UNITED KINGDOM", "Europe", 51.51, -0.13),
    "Amsterdam": ("NETHERLANDS", "Europe", 52.37, 4.90),
}
CITY_ALIASES = {
    "bogotá": "Bogota", "ciudad de mexico": "Mexico City", "cdmx": "Mexico City",
    "santiago de chile": "Santiago", "salvador de bahia": "Salvador",
    "são paulo": "Sao Paulo", "nyc": "New York City", "new york": "New York City",
    "washington": "Washington DC", "athen": "Athens", "roma": "Rome",
    "lisboa": "Lisbon", "sf": "San Francisco",
}

# Raw spellings -> canonical member country
COUNTRY_FIX = {
    "UNITED STATED": "UNITED STATES", "USA": "UNITED STATES", "US": "UNITED STATES",
    "UK": "UNITED KINGDOM", "THE NETHERLANDS": "NETHERLANDS", "TURKIYE": "TURKEY",
    "CZECHIA": "CZECH REPUBLIC", "RÉUNION": "REUNION",
    "U.S. VIRGIN ISLANDS": "VIRGIN ISLANDS (U.S.)",
}

# Member country -> (region, lat, lon of main academic hub / capital)
COUNTRIES = {
    "UNITED STATES": ("North America", 39.0, -90.0), "CANADA": ("North America", 43.7, -79.4),
    "MEXICO": ("Latin America", 19.4, -99.1), "BRAZIL": ("Latin America", -23.5, -46.6),
    "CUBA": ("Latin America", 23.1, -82.4), "CHILE": ("Latin America", -33.4, -70.7),
    "COLOMBIA": ("Latin America", 4.7, -74.1), "ARGENTINA": ("Latin America", -34.6, -58.4),
    "PERU": ("Latin America", -12.0, -77.0), "ECUADOR": ("Latin America", -0.2, -78.5),
    "URUGUAY": ("Latin America", -34.9, -56.2), "PUERTO RICO": ("Latin America", 18.5, -66.1),
    "COSTA RICA": ("Latin America", 9.9, -84.1), "GUATEMALA": ("Latin America", 14.6, -90.5),
    "VENEZUELA": ("Latin America", 10.5, -66.9), "BOLIVIA": ("Latin America", -16.5, -68.1),
    "EL SALVADOR": ("Latin America", 13.7, -89.2), "DOMINICAN REPUBLIC": ("Latin America", 18.5, -69.9),
    "HONDURAS": ("Latin America", 14.1, -87.2), "NICARAGUA": ("Latin America", 12.1, -86.3),
    "PARAGUAY": ("Latin America", -25.3, -57.6), "PANAMA": ("Latin America", 9.0, -79.5),
    "JAMAICA": ("Latin America", 18.0, -76.8), "TRINIDAD AND TOBAGO": ("Latin America", 10.7, -61.5),
    "BARBADOS": ("Latin America", 13.1, -59.6), "HAITI": ("Latin America", 18.5, -72.3),
    "BAHAMAS": ("Latin America", 25.0, -77.3), "CURACAO": ("Latin America", 12.1, -68.9),
    "BELIZE": ("Latin America", 17.3, -88.8), "MARTINIQUE": ("Latin America", 14.6, -61.0),
    "VIRGIN ISLANDS (U.S.)": ("Latin America", 18.3, -64.9), "SURINAME": ("Latin America", 5.8, -55.2),
    "FRENCH GUIANA": ("Latin America", 4.9, -52.3), "BERMUDA": ("North America", 32.3, -64.8),
    "UNITED KINGDOM": ("Europe", 51.5, -0.1), "SPAIN": ("Europe", 40.4, -3.7),
    "GERMANY": ("Europe", 52.5, 13.4), "FRANCE": ("Europe", 48.9, 2.4),
    "SWITZERLAND": ("Europe", 47.4, 8.5), "NETHERLANDS": ("Europe", 52.4, 4.9),
    "ITALY": ("Europe", 41.9, 12.5), "NORWAY": ("Europe", 59.9, 10.8),
    "BELGIUM": ("Europe", 50.8, 4.4), "PORTUGAL": ("Europe", 38.7, -9.1),
    "SWEDEN": ("Europe", 59.3, 18.1), "DENMARK": ("Europe", 55.7, 12.6),
    "IRELAND": ("Europe", 53.3, -6.3), "POLAND": ("Europe", 52.2, 21.0),
    "AUSTRIA": ("Europe", 48.2, 16.4), "FINLAND": ("Europe", 60.2, 24.9),
    "HUNGARY": ("Europe", 47.5, 19.0), "CZECH REPUBLIC": ("Europe", 50.1, 14.4),
    "RUSSIA": ("Europe", 55.8, 37.6), "ROMANIA": ("Europe", 44.4, 26.1),
    "GREECE": ("Europe", 38.0, 23.7), "ICELAND": ("Europe", 64.1, -21.9),
    "CROATIA": ("Europe", 45.8, 16.0), "SERBIA": ("Europe", 44.8, 20.5),
    "BULGARIA": ("Europe", 42.7, 23.3), "LUXEMBOURG": ("Europe", 49.6, 6.1),
    "LITHUANIA": ("Europe", 54.7, 25.3), "CYPRUS": ("Europe", 35.2, 33.4),
    "ESTONIA": ("Europe", 59.4, 24.8), "ALBANIA": ("Europe", 41.3, 19.8),
    "UKRAINE": ("Europe", 50.5, 30.5), "REUNION": ("Africa", -20.9, 55.5),
    "TURKEY": ("Asia", 41.0, 29.0), "ISRAEL": ("Asia", 32.1, 34.8),
    "JAPAN": ("Asia", 35.7, 139.7), "CHINA": ("Asia", 39.9, 116.4),
    "INDIA": ("Asia", 28.6, 77.2), "SOUTH KOREA": ("Asia", 37.6, 127.0),
    "TAIWAN": ("Asia", 25.0, 121.5), "UNITED ARAB EMIRATES": ("Asia", 25.2, 55.3),
    "HONG KONG": ("Asia", 22.3, 114.2), "MALAYSIA": ("Asia", 3.1, 101.7),
    "PHILIPPINES": ("Asia", 14.6, 121.0), "ARMENIA": ("Asia", 40.2, 44.5),
    "IRAQ": ("Asia", 33.3, 44.4), "INDONESIA": ("Asia", -6.2, 106.8),
    "THAILAND": ("Asia", 13.8, 100.5), "CAMBODIA": ("Asia", 11.6, 104.9),
    "QATAR": ("Asia", 25.3, 51.5), "EAST TIMOR": ("Asia", -8.6, 125.6),
    "LEBANON": ("Asia", 33.9, 35.5), "VIETNAM": ("Asia", 21.0, 105.8),
    "GEORGIA": ("Asia", 41.7, 44.8), "PAKISTAN": ("Asia", 33.7, 73.1),
    "SAUDI ARABIA": ("Asia", 24.7, 46.7), "SINGAPORE": ("Asia", 1.35, 103.8),
    "AUSTRALIA": ("Oceania", -33.9, 151.2), "NEW ZEALAND": ("Oceania", -36.8, 174.8),
    "AMERICAN SAMOA": ("Oceania", -14.3, -170.7), "FRENCH POLYNESIA": ("Oceania", -17.5, -149.6),
    "GHANA": ("Africa", 5.6, -0.2), "SOUTH AFRICA": ("Africa", -33.9, 18.4),
    "EGYPT": ("Africa", 30.0, 31.2), "KENYA": ("Africa", -1.3, 36.8),
    "MOROCCO": ("Africa", 34.0, -6.8), "CAMEROON": ("Africa", 3.9, 11.5),
    "SENEGAL": ("Africa", 14.7, -17.5), "CABO VERDE": ("Africa", 14.9, -23.5),
    "ALGERIA": ("Africa", 36.8, 3.1), "NIGERIA": ("Africa", 9.1, 7.5),
    "ZAMBIA": ("Africa", -15.4, 28.3), "MOZAMBIQUE": ("Africa", -25.9, 32.6),
}
