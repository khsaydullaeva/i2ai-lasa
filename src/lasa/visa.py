"""Coarse visa-requirement rules (member country -> host country).

APPROXIMATE, 2023-2026 policies, simplified to 'visa / no visa' (eTA counts as
no visa).  Used only as a model feature and as a visa-openness indicator.
The team must verify against official government sources before relying on
any single pairing; edit the sets below to correct a rule.
"""
from .config import COUNTRIES

EU_EFTA = {"SPAIN", "FRANCE", "GERMANY", "ITALY", "PORTUGAL", "NETHERLANDS", "BELGIUM",
           "LUXEMBOURG", "SWITZERLAND", "AUSTRIA", "NORWAY", "SWEDEN", "DENMARK", "FINLAND",
           "ICELAND", "IRELAND", "POLAND", "CZECH REPUBLIC", "HUNGARY", "GREECE", "CROATIA",
           "ESTONIA", "LITHUANIA", "ROMANIA", "BULGARIA", "CYPRUS"}
SCHENGEN_HOSTS = EU_EFTA - {"IRELAND", "CYPRUS"}
RICH_ASIA_PAC = {"JAPAN", "SOUTH KOREA", "TAIWAN", "AUSTRALIA", "NEW ZEALAND", "SINGAPORE", "ISRAEL"}
US_TERR = {"UNITED STATES", "PUERTO RICO", "VIRGIN ISLANDS (U.S.)", "AMERICAN SAMOA"}
FR_NL_TERR = {"MARTINIQUE", "REUNION", "FRENCH GUIANA", "FRENCH POLYNESIA", "CURACAO"}

VISA_FREE = {
    "US": US_TERR | {"CANADA", "BERMUDA", "CHILE", "UNITED KINGDOM", "QATAR"}
          | (EU_EFTA - {"ROMANIA", "BULGARIA", "CYPRUS"}) | RICH_ASIA_PAC,
    "CANADA": US_TERR | {"CANADA", "BERMUDA", "CHILE", "MEXICO", "UNITED KINGDOM", "BARBADOS",
                         "BAHAMAS", "UNITED ARAB EMIRATES", "HONG KONG"} | EU_EFTA | RICH_ASIA_PAC,
    "SCHENGEN": US_TERR | FR_NL_TERR | {"CANADA", "BERMUDA", "MEXICO", "BRAZIL", "ARGENTINA",
                "CHILE", "COLOMBIA", "PERU", "URUGUAY", "PARAGUAY", "VENEZUELA", "COSTA RICA",
                "GUATEMALA", "HONDURAS", "EL SALVADOR", "NICARAGUA", "PANAMA", "BARBADOS",
                "TRINIDAD AND TOBAGO", "BAHAMAS", "UNITED KINGDOM", "UNITED ARAB EMIRATES",
                "HONG KONG", "MALAYSIA", "GEORGIA", "UKRAINE", "SERBIA", "ALBANIA"}
                | EU_EFTA | RICH_ASIA_PAC,
    "UK": US_TERR | FR_NL_TERR | {"CANADA", "BERMUDA", "MEXICO", "BRAZIL", "ARGENTINA", "CHILE",
          "URUGUAY", "PARAGUAY", "COSTA RICA", "GUATEMALA", "EL SALVADOR", "NICARAGUA", "PANAMA",
          "BARBADOS", "BAHAMAS", "TRINIDAD AND TOBAGO", "PERU", "UNITED ARAB EMIRATES",
          "HONG KONG", "MALAYSIA"} | EU_EFTA | RICH_ASIA_PAC,
}
# Latin American hosts: open to the Americas/Europe/rich Asia-Pacific, with exceptions
_LATAM_OPEN = (US_TERR | FR_NL_TERR | EU_EFTA | RICH_ASIA_PAC | {"CANADA", "BERMUDA", "UNITED KINGDOM"}
               | {c for c, v in COUNTRIES.items() if v[0] == "Latin America"})
_LATAM_EXCEPT = {
    "MEXICO": {"CUBA", "HAITI", "ECUADOR", "BRAZIL", "VENEZUELA", "PERU", "DOMINICAN REPUBLIC"},
    "BRAZIL": {"UNITED STATES", "CANADA", "AUSTRALIA", "CUBA", "HAITI", "DOMINICAN REPUBLIC"},
    "CHILE": {"CUBA", "HAITI", "DOMINICAN REPUBLIC", "VENEZUELA"},
}
_LATAM_DEFAULT_EXCEPT = {"CUBA", "HAITI"}


def host_group(host_country: str) -> str:
    if host_country in US_TERR:
        return "US"
    if host_country == "CANADA":
        return "CANADA"
    if host_country in SCHENGEN_HOSTS:
        return "SCHENGEN"
    if host_country == "UNITED KINGDOM":
        return "UK"
    return "LATAM"


def visa_required(member_country: str, host_country: str | None) -> int:
    """1 if members from `member_country` (approximately) need a visa for `host_country`."""
    if host_country is None or member_country == host_country:
        return 0
    g = host_group(host_country)
    if g == "LATAM":
        exc = _LATAM_EXCEPT.get(host_country, _LATAM_DEFAULT_EXCEPT)
        return int(member_country not in _LATAM_OPEN or member_country in exc)
    return int(member_country not in VISA_FREE[g])


# ---------------------------------------------------------------------------
# Graded, time-varying visa burden (used by the forecasting model)
# ---------------------------------------------------------------------------
# 0 no visa · 1 online authorisation only (ESTA / eTA / UK ETA / ETIAS)
# 2 e-visa, or visa waived for holders of a US/Schengen visa
# 3 consular visa · 4 severe: entry suspension, no consular service, or wait > ~6 months
# Rules approximate country-level policy by congress year (see data/external/SOURCES.md).
VISA_FEE_USD = {0: 0, 1: 20, 2: 60, 3: 150, 4: 400}
ETIAS_FROM = 2028
LATAM = {c for c, v in COUNTRIES.items() if v[0] == "Latin America"} - US_TERR
# US B1/B2 interview waits of roughly 6+ months, by origin and year
US_LONG_WAIT = {"MEXICO": range(2022, 2025), "COLOMBIA": range(2022, 2040), "BRAZIL": range(2022, 2024),
                "PERU": range(2023, 2026), "ECUADOR": range(2022, 2026)}


def _us_level(m: str, year: int) -> int:
    if m in US_TERR or m in {"CANADA", "BERMUDA"}:
        return 0
    if m in VISA_FREE["US"]:
        return 1                                   # Visa Waiver Program -> ESTA
    if m == "CUBA":
        return 4                                   # Havana drawdown 2017; partial suspension 2026
    if m == "VENEZUELA":
        return 4 if year >= 2019 else 3            # no US consular service since 2019
    if m in US_LONG_WAIT and year in US_LONG_WAIT[m]:
        return 4
    # Changes after the May 2025 congress (entry suspensions, $250 visa integrity fee,
    # end of most interview waivers, stricter vetting) apply from 2026.
    if year >= 2026 and m != "ARGENTINA":
        return 4
    return 3


def _canada_level(m: str, year: int) -> int:
    if m in US_TERR or m == "BERMUDA":
        return 0
    if m == "MEXICO":
        return 1 if year < 2024 else 3             # visa reimposed 29 Feb 2024
    if m == "BRAZIL":
        return 2                                   # eTA if holding a US visa
    if m in {"ARGENTINA", "COSTA RICA", "URUGUAY", "PANAMA", "TRINIDAD AND TOBAGO"}:
        return 2 if year >= 2023 else 3            # June 2023 conditional eTA expansion
    if m == "VENEZUELA":
        return 4
    return 1 if m in VISA_FREE["CANADA"] else 3


def _schengen_level(m: str, host: str, year: int) -> int:
    if m in EU_EFTA:
        return 0
    if m in VISA_FREE["SCHENGEN"]:
        return 1 if year >= ETIAS_FROM else 0
    return 3


def _latam_level(m: str, host: str, year: int) -> int:
    if m == "CUBA" or m == "HAITI":
        return 3
    if m == "VENEZUELA":
        start = {"CHILE": 2019, "PERU": 2019, "PANAMA": 2017, "MEXICO": 2022, "ECUADOR": 2019}.get(host)
        return 3 if start and year >= start else 0
    if host == "MEXICO":
        if m == "BRAZIL":
            return 0 if year < 2022 else 3 if year < 2026 else 2   # visa 2021, e-SAE Feb 2026
        if m == "ECUADOR":
            return 3 if year >= 2021 else 0
        if m == "PERU":
            return 2 if year >= 2024 else 0
    if host == "BRAZIL" and m in US_TERR | {"CANADA", "AUSTRALIA"}:
        return 2 if year >= 2025 else 0 if year >= 2019 else 3       # e-visa from Apr 2025
    exc = _LATAM_EXCEPT.get(host, _LATAM_DEFAULT_EXCEPT)
    if m not in _LATAM_OPEN or m in exc:
        return 2 if COUNTRIES.get(m, ("",))[0] == "Asia" else 3       # many waive with US visa
    return 0


def visa_level(member_country: str, host_country: str | None, year: int = 2029) -> int:
    """Graded visa burden (0-4) for members of `member_country` attending in `host_country`."""
    if host_country is None or member_country == host_country:
        return 0
    if host_country in US_TERR and member_country in US_TERR:
        return 0
    g = host_group(host_country)
    if g == "US":
        return _us_level(member_country, year)
    if g == "CANADA":
        return _canada_level(member_country, year)
    if g == "SCHENGEN":
        return _schengen_level(member_country, host_country, year)
    if g == "UK":
        if member_country in EU_EFTA | VISA_FREE["UK"]:
            return 1 if year >= 2025 else 0        # UK ETA
        return 3
    return _latam_level(member_country, host_country, year)
