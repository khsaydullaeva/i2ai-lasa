"""Build data/external/city_photos.csv: one freely licensed photo per city for the app's hero animation.

Uses each city's Wikipedia lead image (Wikimedia Commons) and records author and licence for the
credits panel. The app hot-links the Commons thumbnail; nothing is stored in the repo except the table.
Run: PYTHONPATH=src .venv/bin/python -m lasa.city_photos
"""
from __future__ import annotations

import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from .config import CITIES

EXTERNAL = __import__("pathlib").Path(__file__).resolve().parents[2] / "data" / "external"
UA = {"User-Agent": "lasa-host-city-assistant/0.1 (student research project)"}
WIKI_TITLE = {"Bogota": "Bogotá", "Washington DC": "Washington, D.C.", "Salvador": "Salvador, Bahia",
              "Santiago": "Santiago", "San Juan": "San Juan, Puerto Rico", "Cartagena": "Cartagena, Colombia",
              "Sao Paulo": "São Paulo"}
# Optional manual override when the lead image is a map, flag or busy collage: city -> Commons file name.
OVERRIDE: dict[str, str] = {}


def _get(url: str, tries: int = 5) -> dict:
    for i in range(tries):  # be polite: Wikimedia answers 429 to bursts
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                time.sleep(1.0)
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def _strip(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def lead_file(city: str) -> str | None:
    if city in OVERRIDE:
        return OVERRIDE[city]
    title = WIKI_TITLE.get(city, city)
    q = urllib.parse.urlencode({"action": "query", "prop": "pageimages", "piprop": "name", "titles": title,
                                "redirects": 1, "format": "json"})
    pages = _get(f"https://en.wikipedia.org/w/api.php?{q}")["query"]["pages"]
    return next(iter(pages.values())).get("pageimage")


def file_info(name: str, width: int = 500) -> dict:
    q = urllib.parse.urlencode({"action": "query", "titles": f"File:{name}", "prop": "imageinfo",
                                "iiprop": "url|extmetadata", "iiurlwidth": width, "format": "json"})
    page = next(iter(_get(f"https://commons.wikimedia.org/w/api.php?{q}")["query"]["pages"].values()))
    ii = page["imageinfo"][0]
    md = ii.get("extmetadata", {})
    return dict(photo_url=ii["thumburl"], source_page=ii["descriptionurl"],
                author=_strip(md.get("Artist", {}).get("value", ""))[:120],
                license=_strip(md.get("LicenseShortName", {}).get("value", "")))


def main() -> None:
    out = EXTERNAL / "city_photos.csv"
    done = pd.read_csv(out).set_index("city") if out.exists() else pd.DataFrame()
    rows = []
    for city in CITIES:
        if city in done.index and isinstance(done.loc[city].get("photo_url"), str):
            rows.append(dict(city=city, **done.loc[city].to_dict()))
            continue
        try:
            name = lead_file(city)
            rows.append(dict(city=city, file=name, **file_info(name)) if name else dict(city=city))
        except Exception as e:  # keep going; the app falls back to a coloured tile with the city name
            print(f"{city}: {e}")
            rows.append(dict(city=city))
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(df[["city", "file", "license"]].to_string())


if __name__ == "__main__":
    main()
