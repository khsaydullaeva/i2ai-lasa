"""LASA Host-City Decision Assistant - Streamlit front end.

    streamlit run app.py
"""
from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
try:  # Streamlit Cloud: secrets -> environment
    for k, v in st.secrets.items():
        if isinstance(v, str):
            os.environ.setdefault(k, v)
except Exception:
    pass

from lasa.config import CITIES, MODEL_DIR, PROCESSED_DIR  # noqa: E402

st.set_page_config(page_title="LASA Host-City Assistant", page_icon="🌎", layout="wide")


@st.cache_resource(show_spinner="Training the forecasting model (first run only)...")
def ensure_model():
    if not (MODEL_DIR / "registration_model.joblib").exists():
        from lasa import model
        model.main()
    return True


ensure_model()
from lasa.tools import (DEFAULT_WEIGHTS, check_bid_eligibility, compare_candidate_cities,  # noqa: E402
                        explain_model, forecast_registrations, get_city_profile)

# ----------------------------------------------------------------------------- style
# Burgundy theme matching the poster: flat colours only (no gradients). Burgundy hero and data highlights,
# LASA yellow accents, red for losses, warm greys for context. Motion is CSS-only and switches off for prefers-reduced-motion.
LASA_PURPLE, LASA_PURPLE_DK, LASA_RED, LASA_TEAL, LASA_YELLOW, LASA_CREAM = (
    "#7d004a", "#420027", "#db3137", "#539c95", "#f7cd36", "#fefaeb")
INK, INK2, MUTED, GRID = "#1f1d1d", "#5a5555", "#a6a1a1", "#e6e3e3"
ACCENT, ACCENT_LIGHT, ACCENT_TINT = "#7d004a", "#b8779b", "#f1e3ea"
NEUTRAL_DARK, NEUTRAL, NEUTRAL_LIGHT = "#5a5555", "#a6a1a1", "#d9d6d6"
LOSS, RANGE_TINT = "#db3137", "#ecc9dc"
BLUE, ORANGE = ACCENT, NEUTRAL      # roles used below: highlighted series / context series
FORMAT_COLORS = {"In person": ACCENT, "Hybrid": LASA_YELLOW, "Virtual": NEUTRAL_LIGHT}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Inter:wght@400;500;600;700&display=swap');
@property --n { syntax: '<integer>'; initial-value: 0; inherits: false; }
:root { --night:#420027; --night2:#5c0036; --jade:#7d004a; --jade-lt:#b8779b; --mari:#f7cd36; --coral:#db3137;
        --ink:#1f1d1d; --ink2:#5a5555; --muted:#807979; --line:#e6e3e3; --paper:#fbf9f9; --card:#fff;
        --display:'Bricolage Grotesque', 'Inter', system-ui, sans-serif; --sans:'Inter', system-ui, sans-serif;
        --shadow: 0 1px 2px rgba(31,29,29,.05), 0 10px 30px -12px rgba(31,29,29,.14);
        --ease: cubic-bezier(.2,.8,.2,1); }
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, label, p, li, .section-note, .kpi, .insight,
.hero, .lasa-footer, .pill, .bigcard, .step, .step * { font-family: var(--sans); }
.stApp { background-color: var(--paper); }
header[data-testid="stHeader"] { background: transparent; }
.stMarkdown p, .stMarkdown li { font-size: .97rem; line-height: 1.68; color: #333030; }
.block-container { padding-top: 1.4rem; padding-bottom: 0; max-width: 1200px; }
h1, h2, h3, h4 { font-family: var(--display) !important; color: var(--ink) !important; letter-spacing: -.02em; }
h4 { font-size: 1.35rem !important; font-weight: 700 !important; margin-top: 1rem !important; }

@keyframes rise   { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes count  { from { --n: 0; } to { --n: var(--to); } }
@keyframes pulse  { 0% { transform: scale(.6); opacity: .9; } 100% { transform: scale(2.6); opacity: 0; } }

/* hero: night sky with drifting aurora and live travel arcs */
.hero { position: relative; overflow: hidden; isolation: isolate; border-radius: 30px; margin-bottom: 1.4rem;
        padding: 2.6rem 2.8rem 2.2rem; color: #fff; background: var(--night);
        box-shadow: 0 30px 60px -30px rgba(66,0,39,.8); display: flex; flex-wrap: wrap; gap: 1rem 2rem;
        animation: rise .7s var(--ease) both; }
.hero .eyebrow { display:inline-flex; align-items:center; gap:.5rem; background: rgba(255,255,255,.08);
                 border: 1px solid rgba(255,255,255,.14); color: #fde68a; font-weight: 600; font-size: .75rem;
                 letter-spacing: .1em; text-transform: uppercase; padding: .35rem .85rem; border-radius: 999px; }
.hero .eyebrow i { width:8px; height:8px; border-radius:50%; background: var(--mari); position:relative; }
.hero .eyebrow i::after { content:""; position:absolute; inset:0; border-radius:50%; background: var(--mari);
                          animation: pulse 1.8s ease-out infinite; }
.hero h1 { font-family: var(--display) !important; font-size: 3.1rem; font-weight: 800; line-height: 1.02;
           margin: 1rem 0 .8rem; color: #fff !important; letter-spacing: -.035em; }
.hero h1 em { font-style: normal; color: var(--mari); }
.hero p { margin: 0; color: rgba(255,255,255,.82) !important; font-size: 1.02rem; line-height: 1.68; max-width: 560px; }
.hero > div:first-child { flex: 1 1 380px; min-width: 0; }
.hero .art { position: relative; align-self: center; flex: 1 1 360px; max-width: 500px; margin: 0 auto; }
/* city reel: photos light up one by one and land on the chosen city, on a loop (keyframes built in city_reel) */
.reel { display: grid; grid-template-columns: repeat(3, 1fr); gap: .6rem; padding: .5rem; }
.tile { position: relative; aspect-ratio: 4 / 3; border-radius: 14px; overflow: hidden; background: var(--night2);
        outline: 3px solid transparent; outline-offset: 2px; transform-origin: center; }
.tile img { width: 100%; height: 100%; object-fit: cover; display: block; }
.tile b { position: absolute; left: .4rem; bottom: .35rem; font-size: .7rem; font-weight: 600; color: #fff;
          background: rgba(66,0,39,.8); padding: .12rem .5rem; border-radius: 999px; }
.tile i { position: absolute; top: .4rem; left: .4rem; font-style: normal; font-size: .64rem; font-weight: 800;
          letter-spacing: .06em; text-transform: uppercase; background: var(--mari); color: var(--night);
          padding: .14rem .5rem; border-radius: 999px; opacity: 0; }
.hero .stats { flex: 1 1 100%; display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap:.8rem; margin-top:.8rem; }
.hero .stat { background: rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.12); border-radius: 18px;
              padding: .85rem 1.1rem; backdrop-filter: blur(8px); transition: transform .25s var(--ease), background .25s;
              animation: rise .7s var(--ease) both; }
.hero .stat:nth-child(2) { animation-delay: .08s; } .hero .stat:nth-child(3) { animation-delay: .16s; }
.hero .stat:nth-child(4) { animation-delay: .24s; }
.hero .stat:hover { transform: translateY(-3px); background: rgba(255,255,255,.1); }
.hero .stat b { display:block; font-family: var(--display); font-size: 2rem; font-weight: 800; color:#fff; line-height:1.1;
                letter-spacing: -.03em; }
.hero .stat span { font-size: .78rem; color: rgba(255,255,255,.68); }
.hero .stat b .count { font: inherit; color: inherit; letter-spacing: inherit; }
.count { animation: count 1.8s var(--ease) .2s both; counter-reset: n var(--n); }
.count::after { content: counter(n); }
@media (max-width: 700px) { .hero { padding: 1.8rem 1.6rem; } .hero h1 { font-size: 2.3rem; } }

/* tabs: floating dark dock */
div[data-testid="stTabs"] [role="tablist"] { gap: .2rem; background: var(--night); padding: .4rem; border-radius: 26px;
     width: fit-content; max-width: 100%; overflow: visible; flex-wrap: wrap; box-shadow: 0 14px 30px -14px rgba(66,0,39,.7); }
div[data-testid="stTabs"] [role="tab"] { border-radius: 999px; padding: .55rem 1.15rem; height: auto;
     transition: background .25s var(--ease), transform .25s var(--ease); }
div[data-testid="stTabs"] [role="tab"] p { font-size: .9rem; font-weight: 600; color: rgba(255,255,255,.72); }
div[data-testid="stTabs"] [role="tab"]:not([aria-selected="true"]):hover { background: rgba(255,255,255,.1); }
div[data-testid="stTabs"] [role="tab"]:not([aria-selected="true"]):hover p { color: #fff; }
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background: var(--mari); }
div[data-testid="stTabs"] [role="tab"][aria-selected="true"]:hover { background: #f9d968; }
div[data-testid="stTabs"] [role="tab"]:focus-visible { outline: 2px solid var(--mari); outline-offset: 2px; }
div[data-testid="stTabs"] [aria-selected="true"] p { color: var(--night) !important; font-weight: 700; }
div[data-testid="stTabs"] .react-aria-SelectionIndicator,
button[data-testid="stTabsScrollLeft"], button[data-testid="stTabsScrollRight"] { display:none !important; }
div[data-testid="stTabs"] [role="tabpanel"] { padding-top: 1.3rem; animation: rise .45s var(--ease) both; }

/* headline figure */
.bigcard { position: relative; overflow: hidden; background: var(--card); border-radius: 26px; padding: 1.8rem 2rem;
           margin: .8rem 0 1.1rem; box-shadow: var(--shadow); border: 1.5px solid transparent;
           border-color: var(--jade); animation: rise .6s var(--ease) both; }
.bigcard .bc-label { color: var(--muted); font-size: .76rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }
.bigcard .bc-num { font-family: var(--display); font-size: 4.8rem; font-weight: 800; line-height: 1; margin: .45rem 0 .55rem;
                   letter-spacing: -.045em; color: var(--jade); }
.bigcard .bc-range { color: #333030; font-size: 1rem; line-height: 1.55; }

/* KPI tiles: staggered entrance, lift on hover */
.kpi { position: relative; overflow: hidden; background: var(--card); border: 1px solid var(--line); border-radius: 20px;
       padding: 1.15rem 1.3rem; min-height: 152px; box-shadow: var(--shadow); margin-bottom: .45rem;
       transition: transform .3s var(--ease), box-shadow .3s var(--ease); animation: rise .6s var(--ease) both; }
.kpi::after { content:""; position:absolute; left:0; right:0; bottom:0; height:3px; background: var(--jade);
              transform: scaleX(0); transform-origin: left; transition: transform .4s var(--ease); }
.kpi:hover { transform: translateY(-4px); box-shadow: 0 2px 4px rgba(31,29,29,.05), 0 22px 40px -18px rgba(31,29,29,.3); }
.kpi:hover::after { transform: scaleX(1); }
div[data-testid="stColumn"]:nth-child(2) .kpi { animation-delay: .07s; }
div[data-testid="stColumn"]:nth-child(3) .kpi { animation-delay: .14s; }
div[data-testid="stColumn"]:nth-child(4) .kpi { animation-delay: .21s; }
.kpi .label { color: var(--muted); font-size: .72rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
              line-height: 1.4; }
.kpi .value { font-family: var(--display); color: var(--ink); font-size: 2rem; font-weight: 800; margin-top: .4rem;
              line-height: 1.1; letter-spacing: -.035em; }
.kpi .value.accent { color: var(--jade); }
.kpi .sub { color: var(--ink2); font-size: .83rem; margin-top: .4rem; line-height: 1.5; }

.insight { position: relative; border-radius: 20px; padding: 1.1rem 1.4rem 1.1rem 3.4rem; color: #333030; font-size: .97rem;
           line-height: 1.7; margin: .8rem 0 1.5rem; background: #fff8e6;
           border: 1px solid #f3e3b5; animation: rise .6s var(--ease) both; }
.insight::before { content:"✦"; position:absolute; left: 1.2rem; top: 1rem; width: 1.6rem; height: 1.6rem; border-radius: 50%;
                   background: var(--night); color: var(--mari); display:flex; align-items:center; justify-content:center;
                   font-size: .8rem; }
.insight b { color: var(--ink); }
.section-note { color: var(--muted); font-size: .9rem; line-height: 1.6; margin-top: -.4rem; margin-bottom: 1rem; }
.pill { display:inline-block; padding:.22rem .7rem; border-radius:999px; font-size:.72rem; font-weight:700; }
.pill.ok { background:#d9f5ea; color:#08704e; } .pill.warn { background:#fff1cc; color:#8a5a00; }
.pill.bad { background:#fbecec; color:#a1191f; } .pill.unk { background:#f2eeef; color:#5a5555; }

/* streamlit widgets */
div[data-testid="stDataFrame"], div[data-testid="stVegaLiteChart"] { background: var(--card); border-radius: 20px;
     border: 1px solid var(--line); box-shadow: var(--shadow); animation: rise .6s var(--ease) both; }
div[data-testid="stDataFrame"] { overflow: hidden; }
div[data-testid="stVegaLiteChart"] { padding-top: .6rem; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { border-radius: 14px !important; background: #fff;
     transition: box-shadow .2s; }
div[data-baseweb="select"] > div:focus-within, div[data-baseweb="input"] > div:focus-within {
     box-shadow: 0 0 0 4px rgba(125,0,74,.18); }
.stButton button { border-radius: 999px; border: none; background: var(--night); color: #fff; font-weight: 600;
                   padding: .45rem 1.1rem; transition: transform .2s var(--ease), box-shadow .2s var(--ease); }
.stButton button:hover { color: var(--night); background: var(--mari); transform: translateY(-2px);
                         box-shadow: 0 10px 20px -10px rgba(247,205,54,.8); }
div[data-testid="stAlert"] { border-radius: 16px; }
span[data-baseweb="tag"] { border-radius: 999px !important; }
div[data-testid="stExpander"] details { border-radius: 16px; background: #fff; }

/* sidebar: timeline */
section[data-testid="stSidebar"] { background: #fff; border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] h3 { font-family: var(--sans) !important; color: var(--muted) !important;
     font-size: .72rem !important; text-transform: uppercase; letter-spacing: .14em; font-weight: 700 !important; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"], section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
     font-size:.78rem !important; line-height:1.6; color: var(--muted) !important; }
.step { position: relative; display:flex; gap:.9rem; padding:.55rem .6rem .9rem; border-radius: 14px;
        transition: background .25s var(--ease); }
.step:not(:last-child)::before { content:""; position:absolute; left: calc(.6rem + 13px); top: 2.3rem; bottom: -.3rem;
                                 width: 2px; background: var(--line); }
.step:hover { background: #f6f3f4; }
.step .n { flex:none; position:relative; z-index:1; width:28px; height:28px; border-radius:50%; background: #fff;
           border: 2px solid var(--jade); color: var(--jade); font-weight:700; font-size:.78rem;
           display:flex; align-items:center; justify-content:center; transition: all .25s var(--ease); }
.step:hover .n { background: var(--jade); color: #fff; transform: scale(1.08); }
.step b { display:block; font-size:.88rem; color: var(--ink); margin-bottom:.15rem; line-height:1.3; }
.step span { display:block; font-size:.8rem; color: var(--ink2); line-height:1.5; }
hr { margin: 2rem 0 !important; border-color: var(--line) !important; }
.lasa-footer { position: relative; background: var(--night); color: #fff; margin: 3.5rem -5rem 0; padding: 2rem 5rem;
               font-size: .85rem; line-height: 1.6; }
.lasa-footer::before { content:""; position:absolute; left:0; right:0; top:0; height:4px; background: var(--mari); }
.lasa-footer span { color: rgba(255,255,255,.6); }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
  .count { --n: var(--to); }
  .tile.picked { transform: scale(1.2); outline-color: var(--mari); z-index: 3; }
  .tile:not(.picked) { opacity: .35; filter: grayscale(1); } .tile i { opacity: 1; }
}
</style>""", unsafe_allow_html=True)


@st.cache_data
def city_photos() -> dict:
    """City -> (photo url, credit line, source page). Freely licensed Wikimedia Commons images."""
    path = ROOT / "data" / "external" / "city_photos.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path).dropna(subset=["photo_url"])
    return {r.city: (r.photo_url, f"{r.author or 'unknown'} · {r.license}", r.source_page)
            for r in df.fillna("").itertuples()}


REEL_POOL = ["Paris", "Bogota", "Madrid", "San Francisco", "Lisbon", "Rio de Janeiro", "Athens", "Salvador"]


def city_reel(picked: str) -> str:
    """Hero animation, looping: six host-city photos light up in turn (fast pass, then a slowing pass),
    the reel lands on `picked` (it grows, the others fade), holds, resets and plays again.
    Each tile gets its own keyframes over one shared cycle so every loop stays in sync. CSS only."""
    photos = city_photos()
    others = [c for c in REEL_POOL if c != picked][:5]
    order = others[:4] + [picked] + others[4:]          # chosen city sits bottom-centre
    k = order.index(picked)
    t0, fast, slow, hop_fast, hop_slow, grow, hold, reset = 0.3, 0.2, 0.36, 0.3, 0.42, 0.6, 2.6, 0.6
    land = t0 + len(order) * fast + k * slow + 0.25
    cycle = land + grow + hold + reset
    pct = lambda t: f"{100 * t / cycle:.2f}%"
    base = "transform: scale(1); outline-color: transparent; opacity: 1; filter: none; box-shadow: none"
    up = "transform: scale(1.12); outline-color: var(--mari); z-index: 2"
    rest = "transform: scale(1); outline-color: transparent"
    css, tiles = [], []
    for i, c in enumerate(order):
        hops = [(t0 + i * fast, hop_fast)] + ([(t0 + len(order) * fast + i * slow, hop_slow)] if i <= k else [])
        stops = [f"0% {{ {base} }}"]
        for st_, d in hops:
            stops += [f"{pct(st_)} {{ {rest} }}", f"{pct(st_ + .45 * d)} {{ {up} }}", f"{pct(st_ + d)} {{ {rest} }}"]
        end = ("transform: scale(1.2); outline-color: var(--mari); z-index: 3; box-shadow: 0 18px 36px -12px rgba(0,0,0,.7)"
               if c == picked else "opacity: .35; filter: grayscale(1)")
        start = rest if c == picked else "opacity: 1; filter: grayscale(0)"
        stops += [f"{pct(land)} {{ {start} }}", f"{pct(land + grow)} {{ {end} }}",
                  f"{pct(land + grow + hold)} {{ {end} }}", f"100% {{ {base} }}"]
        css.append(f"@keyframes reel{i} {{ {' '.join(stops)} }}")
        url = photos.get(c, ("",))[0]
        img = f'<img src="{html.escape(url)}" alt="{html.escape(c)}" loading="eager">' if url else ""
        badge = '<i style="animation: reelbadge {:.2f}s linear infinite">Forecasting</i>'.format(cycle) if c == picked else ""
        tiles.append(f'<div class="tile{" picked" if c == picked else ""}" '
                     f'style="animation: reel{i} {cycle:.2f}s linear infinite">{img}{badge}<b>{html.escape(c)}</b></div>')
    css.append(f"@keyframes reelbadge {{ 0%, {pct(land + .2)} {{ opacity: 0 }} {pct(land + grow)}, "
               f"{pct(land + grow + hold)} {{ opacity: 1 }} {pct(land + grow + hold + .3)}, 100% {{ opacity: 0 }} }}")
    return f'<style>{" ".join(css)}</style><figure class="art"><div class="reel">{"".join(tiles)}</div></figure>'


# ----------------------------------------------------------------------------- city indicators, in plain words
@st.cache_data
def peer_stats():
    from lasa.factors import city_factors
    ci = pd.read_csv(PROCESSED_DIR / "city_index.csv").set_index("city")
    return ci.join(city_factors(), how="inner")


def _verdict(col, value, higher_is_better, words=("Better than most", "About average", "Worse than most")):
    """Compare a value with the tracked cities: top third / middle / bottom third."""
    vals = peer_stats()[col].dropna()
    share_better = ((vals > value) if higher_is_better else (vals < value)).mean()
    if share_better < 1 / 3:
        return words[0], "ok"
    if share_better > 2 / 3:
        return words[2], "warn"
    return words[1], "unk"


def city_indicator_table(city, prof):
    def rank_row(label, note, value, col):
        if value is None:
            return label, note, "Not listed", ("Outside the list", "unk")
        return label, note, f"#{value:,}", _verdict(col, value, higher_is_better=False,
                                                    words=("Highly ranked", "Mid-ranked", "Lower ranked"))

    def score_row(label, note, value, col):
        return label, note, f"{value:g} / 100", _verdict(col, value, True, words=("Stronger than most", "About average", "Weaker than most"))

    def cost_row(label, note, value, col):
        return label, note, f"${value:,}", _verdict(col, value, False,
                                                     words=("Cheaper than most", "Typical", "Pricier than most"))

    hub = prof["airport_hub_tier_1_3"]
    hub_txt = {3: "Major international hub", 2: "Good international links", 1: "Few direct international flights"}[hub]
    groups = {
        "Appeal to visitors": [
            rank_row("Tourism destination", "Euromonitor 2025 top-100 tourist cities",
                     prof["euromonitor_2025_tourism_rank"], "euromonitor_rank"),
            rank_row("Visitor experience", "Yanolja 2026, how visitors rate the city",
                     prof["yanolja_2026_visitor_rank"], "yanolja_rank"),
            rank_row("Overall city reputation", "Resonance 2026 World's Best Cities",
                     prof["resonance_2026_world_rank"], "resonance_rank"),
        ],
        "How well the city works": [
            score_row("Overall strength", "Oxford Economics 2026; 100 = strongest city worldwide",
                      prof["oxford_2026_overall_score"], "oxford_overall"),
            score_row("Quality of life", "Life expectancy, income equality, housing, culture",
                      prof["oxford_quality_of_life"], "oxford_quality_of_life"),
            score_row("Governance", "Institutions, civil liberties, political stability",
                      prof["oxford_governance"], "oxford_governance"),
        ],
        "Cost for an attendee*": [
            cost_row("Mid-range hotel", "4-star room, per night", prof["hotel_4star_usd_per_night"], "hotel_4star_usd"),
            cost_row("Budget / student hotel", "Per night", prof["budget_hotel_usd_per_night"], "hotel_budget_usd"),
            cost_row("Meals", "Per day", prof["meals_usd_per_day"], "per_diem_usd"),
        ],
        "Safety and getting there*": [
            ("Safety", "Numbeo-based; higher = safer", f"{prof['safety_index_0_100']} / 100",
             _verdict("safety_index", prof["safety_index_0_100"], True,
                      words=("Safer than most", "About average", "Less safe than most"))),
            ("Airport connections", "How easy it is to fly in", hub_txt,
             _verdict("airport_hub_tier", hub, True, words=("Well connected", "Typical", "Harder to reach"))),
        ],
    }
    td = "padding:.4rem .5rem;border-bottom:1px solid #e6e3e3;vertical-align:top"
    html = ""
    for group, rows in groups.items():
        html += (f"<tr><td colspan='3' style='padding:.7rem .5rem .25rem;font-weight:600;color:#1f1d1d'>"
                 f"{group}</td></tr>")
        for label, note, value, (verdict, cls) in rows:
            html += (f"<tr><td style='{td}'>{label}<br><span style='color:#807979;font-size:.78rem'>{note}</span></td>"
                     f"<td style='{td};white-space:nowrap;font-weight:600'>{value}</td>"
                     f"<td style='{td};white-space:nowrap'><span class='pill {cls}'>{verdict}</span></td></tr>")
    return f"<table style='width:100%;border-collapse:collapse;font-size:.88rem'>{html}</table>"

@st.cache_data
def model_card():
    p = MODEL_DIR / "model_card.json"
    return json.loads(p.read_text()) if p.exists() else {}


def kpi(col, label, value, sub="", accent=False):
    col.markdown(f'<div class="kpi"><div class="label">{label}</div>'
                 f'<div class="value{" accent" if accent else ""}">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def chart(c: alt.Chart, height=320):
    return (c.properties(height=height, padding={"left": 12, "right": 22, "top": 8, "bottom": 8})
            .configure(font="Inter", background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK2, titleColor=INK2, gridColor=GRID, domainColor=GRID,
                            tickColor=GRID, labelFontSize=13, titleFontSize=13, titleFontWeight=500, labelPadding=6,
                            ticks=False, domain=False)
            .configure_axisX(grid=False)
            .configure_legend(labelColor=INK2, titleColor=INK2, orient="top", labelFontSize=13,
                              titleFontSize=13, symbolType="circle", symbolSize=110, columnPadding=22,
                              labelLimit=260, padding=4)
            .configure_title(color=INK, fontSize=15, fontWeight=600, anchor="start"))


@st.cache_data
def load_tables():
    cs = pd.read_csv(PROCESSED_DIR / "conference_summary.csv")
    cy = pd.read_csv(PROCESSED_DIR / "country_year.csv")
    bt = pd.read_csv(PROCESSED_DIR / "backtest_results.csv")
    return cs, cy, bt


@st.cache_data
def cached_forecast(city, year):
    return forecast_registrations(city, year)


@st.cache_data
def cached_compare(cities, year, weights_items):
    return compare_candidate_cities(list(cities), year, dict(weights_items))


cs, cy, bt = load_tables()


@st.cache_data(show_spinner="Running the accuracy checks (first run only)...")
def load_accuracy(model_name: str) -> dict:
    """eval/accuracy.py results; recomputed if missing or from an older model."""
    p = MODEL_DIR / "accuracy_eval.json"
    if p.exists():
        d = json.loads(p.read_text())
        if d.get("model") == model_name:
            return d
    sys.path.insert(0, str(ROOT / "eval"))
    from accuracy import compute
    return compute()


def backtest_chart(selected: str):
    keep = [selected, "Naive: 3-congress average"]
    lt = bt[bt.model.isin(keep)][["test_year", "host", "model", "pred_total"]].rename(columns={"pred_total": "v"})
    act = bt.groupby(["test_year", "host"], as_index=False).true_total.first().rename(columns={"true_total": "v"})
    act["model"] = "Actual"
    lt = pd.concat([act, lt])
    lt["label"] = lt.test_year.astype(str) + " · " + lt.host
    dom = ["Actual", selected, "Naive: 3-congress average"]
    enc = alt.Chart(lt).encode(
        x=alt.X("label:N", title=None, axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, ' · ')",
                                                     labelLineHeight=14, labelOverlap=False, labelFontSize=11)),
        y=alt.Y("v:Q", title="Paid registrations", scale=alt.Scale(zero=False), axis=alt.Axis(format="~s")),
        color=alt.Color("model:N", scale=alt.Scale(domain=dom, range=[INK, BLUE, ORANGE]),
                        legend=alt.Legend(title=None)),
        strokeDash=alt.condition("datum.model == 'Actual'", alt.value([1, 0]), alt.value([5, 3])))
    return enc.mark_line(strokeWidth=2) + enc.mark_point(size=60, filled=True).encode(
        tooltip=["label:N", "model:N", alt.Tooltip("v:Q", format=",", title="Paid registrations")])


@st.cache_data
def cached_forecast_fmt(city, year, fmt):
    return forecast_registrations(city, year, fmt)


WF_SHORT = {"Normal level (median of last 5 congresses)": "Normal level|(last 5 median)",
            "Typical past congress conditions": "Typical past|congress",
            "In person vs hybrid/virtual": "In person|vs hybrid", "Host country": "Host|country",
            "Same region as host": "Same|region", "Distance": "Distance",
            "Airfare and visa fee": "Airfare|+ visa fee", "Visa level and home-country crisis": "Visa level|+ crisis",
            "Hotel, meals and tourism appeal": "Hotel, meals|+ tourism", "Other factors": "Other", "Forecast": "Forecast"}


def waterfall_chart(f: dict):
    """Forecast built step by step: normal level, then each host condition, then the total."""
    if not f.get("drivers"):
        return None
    n = f["forecast_paid_registrations"]
    dv = pd.DataFrame(f["drivers"])
    dv = dv[(dv.index == 0) | (dv.change.abs() >= 1)].reset_index(drop=True)
    dv["start"] = dv.total - dv.change
    dv.loc[0, "start"] = 0
    dv = pd.concat([dv, pd.DataFrame([{"step": "Forecast", "total": n, "change": n, "start": 0}])],
                   ignore_index=True)
    dv["step"] = dv.step.map(lambda x: WF_SHORT.get(x, x))
    dv["kind"] = ["Level" if i in (0, len(dv) - 1) else ("Raises" if c >= 0 else "Lowers")
                  for i, c in enumerate(dv.change)]
    dv["label"] = [f"{t:,}" if k == "Level" else f"{c:+,}" for t, c, k in zip(dv.total, dv.change, dv.kind)]
    order = dv.step.tolist()
    wf = alt.Chart(dv).mark_bar(size=34).encode(
        x=alt.X("step:N", sort=order, title=None,
                axis=alt.Axis(labelAngle=0, labelLimit=150, labelFontSize=11,
                              labelExpr="split(datum.label, '|')", labelLineHeight=14)),
        y=alt.Y("start:Q", title=None, axis=alt.Axis(format="~s")), y2="total:Q",
        color=alt.Color("kind:N", scale=alt.Scale(domain=["Level", "Raises", "Lowers"],
                                                  range=[ACCENT, ACCENT_LIGHT, NEUTRAL]),
                        legend=alt.Legend(title=None)),
        tooltip=["step:N", alt.Tooltip("change:Q", format="+,", title="Change"),
                 alt.Tooltip("total:Q", format=",", title="Running total")])
    wl = alt.Chart(dv).mark_text(dy=-10, fontSize=12, color=INK2).encode(
        x=alt.X("step:N", sort=order), y="total:Q", text="label:N")
    return wf + wl


def range_chart(df: pd.DataFrame):
    """Dot = forecast, bar = typical range, grey tick = baseline (if given), one row per city."""
    order = df.sort_values("paid_registrations", ascending=False).city.tolist()
    y = alt.Y("city:N", sort=order, title=None)
    rng = alt.Chart(df).mark_rule(strokeWidth=8, color=RANGE_TINT, strokeCap="round").encode(
        y=y, x=alt.X("low:Q", title="Paid registrations", scale=alt.Scale(zero=False)), x2="high:Q")
    layers = [rng]
    if "baseline" in df:
        layers.append(alt.Chart(df).mark_tick(color=MUTED, thickness=2, size=18).encode(y=y, x="baseline:Q"))
    layers.append(alt.Chart(df).mark_circle(size=140, color=BLUE, opacity=1, stroke="#fff", strokeWidth=2).encode(
        y=y, x="paid_registrations:Q",
        tooltip=["city:N", alt.Tooltip("paid_registrations:Q", title="Forecast", format=","),
                 alt.Tooltip("low:Q", title="Range low", format=","),
                 alt.Tooltip("high:Q", title="Range high", format=",")]))
    layers.append(alt.Chart(df).mark_text(dx=0, dy=-14, color=INK2, fontSize=11).encode(
        y=y, x="paid_registrations:Q", text=alt.Text("paid_registrations:Q", format=",")))
    return alt.layer(*layers)


def trace_visuals(trace: list) -> None:
    """Draw charts for the tool results the agent used, so the answer is not text only."""
    forecasts, compares = {}, {}
    for t in trace:                      # keep the last result per city / per comparison
        out = t.get("output") or {}
        if t["tool"] == "forecast_registrations" and "drivers" in out:
            forecasts[(out["city"], out["year"], out.get("format"))] = out
        elif t["tool"] == "compare_candidate_cities" and out.get("ranking"):
            compares[(out["year"], tuple(r["city"] for r in out["ranking"]))] = out
    for out in compares.values():
        df = pd.DataFrame(out["ranking"])
        df["low"] = [r[0] for r in df.typical_range]
        df["high"] = [r[1] for r in df.typical_range]
        st.markdown(f"**Candidate cities, {out['year']}: forecast and typical range** · "
                    "overlapping bars mean no clear winner")
        st.altair_chart(chart(range_chart(df[["city", "paid_registrations", "low", "high"]]),
                              46 * len(df) + 40), width="stretch")

    def one(out):
        lo, hi = out["typical_range"]
        st.markdown(f"**{out['city']} {out['year']}: how {out['forecast_paid_registrations']:,} is built** "
                    f"(range {lo:,}–{hi:,})")
        st.altair_chart(chart(waterfall_chart(out), 280), width="stretch")

    fs = list(forecasts.values())
    if fs and not compares and len(fs) == 1:
        one(fs[0])
    elif fs:
        with st.expander(f"How each forecast is built ({len(fs)} {'city' if len(fs) == 1 else 'cities'})"):
            for out in fs:
                one(out)

cs["label"] = cs.year.astype(str) + " · " + cs.host_city
cs["Format"] = cs.format.map({"in_person": "In person", "hybrid": "Hybrid", "virtual": "Virtual"})

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### How to use")
    steps = [("Forecast attendance", "Pick a host city and year: expected paid registrations, where they come from, "
              "and how reliable the forecast is."),
             ("Past congresses", "What happened at the last ten congresses and who attended."),
             ("Compare cities", "Rank candidate cities by expected participation, see what visas and tourism "
              "do to each, and check the Bid Book. No API key needed."),
             ("Ask the assistant", "Ask in plain language. Open the agent trace to see every tool call; switch "
              "Guardrails off to show what the safety layer prevents."),
             ("Model & evaluation", "How the model was chosen and how accurate it is.")]
    st.markdown("".join(f'<div class="step"><div class="n">{i}</div><div><b>{t}</b><span>{d}</span></div></div>'
                        for i, (t, d) in enumerate(steps, 1)), unsafe_allow_html=True)
    st.markdown("### About the data")
    st.caption("LASA member records 2017–2026, aggregated to country × congress. "
               "No individual-level data is shown; counts under 5 are suppressed. "
               "City indices: Euromonitor 2025, Oxford Economics 2026 and others.")
    st.caption("Decision support for the LASA Executive Committee — not a selection.")
    st.caption("Intro to AI · Heinz College · Fall 2026 · Group 8")
    with st.expander("Photo credits"):
        st.caption("City photos from Wikimedia Commons, used under their free licences.")
        st.markdown("\n".join(f"- **{c}**: [{credit}]({src})" for c, (_, credit, src) in sorted(city_photos().items())))

# ----------------------------------------------------------------------------- hero
st.markdown("""
<div class="hero">
  <div>
    <div class="eyebrow"><i></i>LASA Host-City Decision Assistant · Pilot</div>
    <h1>Where should LASA <em>meet next?</em></h1>
    <p>How many people will register if LASA holds its congress in a given city? A machine-learning model
       trained on ten congresses (2017–2026) forecasts paid registrations; an AI agent explains the evidence,
       and Bid Book screening and city indicators support the comparison.</p>
  </div>
  {art}
  <div class="stats">
    <div class="stat"><b><span class="count" style="--to:{n_cong}"></span></b><span>congresses of data</span></div>
    <div class="stat"><b><span class="count" style="--to:{n_ctry}"></span></b><span>member countries</span></div>
    <div class="stat"><b><span class="count" style="--to:{n_cities}"></span></b><span>candidate cities</span></div>
    <div class="stat"><b>±<span class="count" style="--to:{rng}"></span>%</b><span>typical forecast range</span></div>
  </div>
</div>""".format(art=city_reel(st.session_state.get("fc_city", "Mexico City")), n_cong=len(cs), n_ctry=cy[cy.paid_registrations > 0].country.nunique(),
                 n_cities=len(CITIES), rng=round(100 * model_card().get("forecast_range", {}).get("pct", 0.2))),
            unsafe_allow_html=True)

tab_forecast, tab_overview, tab_compare, tab_chat, tab_model = st.tabs(
    ["Forecast attendance", "Past congresses", "Compare cities", "Ask the assistant", "Model & evaluation"],
    key="tab", bind="query-params")

# ============================================================================= FORECAST
with tab_forecast:
    st.markdown("#### How many people will register?")
    st.markdown('<div class="section-note">Choose a host city and year. The model forecasts paid registrations '
                'from each member country — based on its recent turnout, distance to the host, the visa burden in that '
                'year, home-country crises, estimated travel cost (airfare + visa) and stay cost (hotel + meals), '
                'tourism appeal, safety, host-country and same-region effects, and format — then adds them up. '
                'All factors are researched by the team, so no bid documents are needed.</div>',
                unsafe_allow_html=True)
    cities_sorted = sorted(CITIES)
    f1, f2, f3 = st.columns([2, 1, 1.4])
    fc_city = f1.selectbox("Host city", cities_sorted, index=cities_sorted.index("Mexico City"), key="fc_city")
    fc_year = f2.number_input("Congress year", 2027, 2040, 2027, key="fc_year")
    fc_fmt = f3.radio("Format", ["in_person", "hybrid"], horizontal=True, key="fc_fmt",
                      format_func=lambda v: "In person" if v == "in_person" else "Hybrid")
    f = cached_forecast_fmt(fc_city, int(fc_year), fc_fmt)
    recent = cs[cs.format != "virtual"].tail(3)
    incl_waivers = (recent.registrations / recent.paid_registrations).mean()
    n, lo, hi, base = (f["forecast_paid_registrations"], f["typical_range"][0], f["typical_range"][1],
                       f["baseline_paid_registrations"])
    st.markdown(f"""
<div class="bigcard">
  <div class="bc-label">Forecast paid registrations · {fc_city} {int(fc_year)} · {"in person" if fc_fmt == "in_person" else "hybrid"}</div>
  <div class="bc-num">{n:,}</div>
  <div class="bc-range">Typical range <b>{lo:,} – {hi:,}</b> &nbsp;·&nbsp; {n - base:+,} ({(n - base) / base:+.0%}) compared with
  LASA's recent normal level of {base:,}</div>
</div>""", unsafe_allow_html=True)
    for wmsg in f.get("warnings", []):
        st.warning(wmsg, icon=":material/warning:")
    k = st.columns(3)
    kpi(k[0], "All registrations incl. fee waivers", f"≈ {n * incl_waivers:,.0f}",
        f"waivers add ~{incl_waivers - 1:.0%} at recent congresses")
    kpi(k[1], "Estimated registration revenue", f"${f['forecast_revenue_usd'] / 1e6:.2f}M",
        "forecast × 2026 average fee per country")
    top_gain = max(f["biggest_changes_vs_baseline"], key=lambda r: r["forecast"] - r["baseline"])
    kpi(k[2], "Biggest gain", top_gain["country"],
        f"{top_gain['baseline']:,} → {top_gain['forecast']:,} ({top_gain['why']})")
    pc, vz = f["participant_costs"], f["visa"]
    k = st.columns(4)
    kpi(k[0], "Average trip cost per attendee", f"${pc['avg_trip_cost_usd']:,}",
        f"students ≈ ${pc['avg_student_trip_cost_usd']:,} (budget hotel)")
    kpi(k[1], "Trip cost from the US", f"${pc['trip_cost_from_us_usd']:,}", "airfare + 4 nights + meals + visa")
    kpi(k[2], "Trip cost from Latin America", f"${pc['trip_cost_from_latin_america_usd']:,}",
        "weighted by forecast attendees")
    blocked = ", ".join(vz["severely_restricted_countries"][:4]) or "none"
    kpi(k[3], "Attendees needing a consular visa", f"{vz['share_needing_consular_visa']:.0%}",
        f"severe barriers: {blocked}")
    st.write("")
    c1, c2 = st.columns([1, 1.15])
    with c1:
        st.markdown("#### Where the registrants come from")
        st.markdown('<div class="section-note">Grey = recent normal level; blue = forecast for this host.</div>',
                    unsafe_allow_html=True)
        r = pd.DataFrame(f["by_region"]).T.reset_index(names="region")
        r = r[r.region.isin(["North America", "Latin America", "Europe"])]
        long = r.melt("region", ["baseline", "forecast"], var_name="series", value_name="regs")
        long["series"] = long.series.map({"baseline": "Recent normal", "forecast": f"Forecast · {fc_city}"})
        grp = alt.Chart(long).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
            x=alt.X("region:N", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("series:N", sort=["Recent normal"]),
            y=alt.Y("regs:Q", title=None, axis=alt.Axis(format="~s", tickCount=4)),
            color=alt.Color("series:N", scale=alt.Scale(range=[NEUTRAL_LIGHT, ACCENT]),
                            sort=["Recent normal"], legend=alt.Legend(title=None)),
            tooltip=["region:N", "series:N", alt.Tooltip("regs:Q", format=",", title="Paid registrations")])
        st.altair_chart(chart(grp, 300), width="stretch")
    with c2:
        st.markdown("#### Countries that change the most, and why")
        mv = pd.DataFrame(f["biggest_changes_vs_baseline"])[["country", "baseline", "forecast", "why"]]
        st.dataframe(mv, hide_index=True, width="stretch", column_config={
            "country": "Country",
            "baseline": st.column_config.NumberColumn("Recent normal", format="localized"),
            "forecast": st.column_config.NumberColumn("Forecast", format="localized"),
            "why": st.column_config.TextColumn("Main drivers", width="large")})
    if f.get("drivers"):
        st.markdown("#### Why this number")
        st.markdown('<div class="section-note">Start from LASA\'s recent normal level, then switch on this host\'s '
                    'conditions one group at a time. Each bar is the change compared with a typical past congress; '
                    'the steps add up exactly to the forecast.</div>', unsafe_allow_html=True)
        st.altair_chart(chart(waterfall_chart(f), 340), width="stretch")
    nct = f.get("new_city_test") or {}
    if nct:
        st.markdown("#### New-city test")
        st.markdown(f'<div class="section-note">Each past host forecast as if LASA had never been there, using '
                    f'only the other congresses. Median error {nct["median_error"]:.0%}, worst '
                    f'{nct["max_error"]:.0%}. A city LASA has never visited should be read with this error in '
                    f'mind.</div>', unsafe_allow_html=True)
        nt = pd.DataFrame(nct["hosts"])
        nt["label"] = nt.year.astype(str) + " · " + nt.host
        nb = alt.Chart(nt).mark_bar(size=22, cornerRadiusTopRight=2, cornerRadiusBottomRight=2).encode(
            y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("error:Q", title="Error of the congress total", axis=alt.Axis(format="%")),
            color=alt.condition(f"datum.error > {f['typical_range'][1] / n - 1:.3f}", alt.value(LASA_RED),
                                alt.value(NEUTRAL)),
            tooltip=["label:N", alt.Tooltip("forecast:Q", format=","), alt.Tooltip("actual:Q", format=","),
                     alt.Tooltip("error:Q", format=".0%")])
        nl = nb.mark_text(align="left", dx=4, fontSize=12, color=INK2).encode(text=alt.Text("error:Q", format=".0%"),
                                                                              color=alt.value(INK2))
        st.altair_chart(chart(nb + nl, 230), width="stretch")
    st.markdown("#### How reliable is this forecast?")
    _m = explain_model()
    meta_bt = pd.DataFrame(_m["backtest"]).set_index("model")
    sel_name = _m["selected_model"]
    g1, g2 = st.columns([1, 1.4])
    with g1:
        _acc = load_accuracy(sel_name)
        st.markdown(f'<div class="insight">Treat this as a <b>rough size, not a precise number</b>. Tested '
                    f'honestly (model chosen using only earlier congresses), congress totals were off by about '
                    f'<b>{_acc["nested"]["total"]:.0%}</b>, against {_acc["nested"]["naive_same_years"]:.0%} for '
                    f'simply carrying recent turnout forward. The range above (±{_acc["range_pct"]:.0%}) covered '
                    f'{_acc["coverage"]["inside"]} of {_acc["coverage"]["n"]} past tests.<br><br>'
                    f'The error is high mainly because LASA has had only six in-person or hybrid hosts to learn '
                    f'from, and turnout swings a lot from year to year for reasons no model saw coming (in 2025 '
                    f'registrations fell in every region). Two cities whose forecasts differ by less than the '
                    f'range should be treated as a tie. See <b>Model &amp; evaluation</b> for the full '
                    f'explanation.</div>', unsafe_allow_html=True)
    with g2:
        st.altair_chart(chart(backtest_chart(sel_name), 260), width="stretch")

# ============================================================================= OVERVIEW
with tab_overview:
    last, prev = cs.iloc[-1], cs.iloc[-2]
    k = st.columns(4)
    kpi(k[0], "Paid registrations 2026", f"{int(last.paid_registrations):,}",
        f"{int(last.paid_registrations - prev.paid_registrations):+,} vs 2025 · {last.host_city}")
    kpi(k[1], "Registration revenue 2026", f"${last.revenue/1e6:.2f}M",
        f"avg fee ${last.avg_fee_paid:.0f} per paid registrant")
    kpi(k[2], "Member countries 2026", f"{int(last.countries)}", "with at least one member on file")
    kpi(k[3], "Acceptance rate 2026", f"{last.acceptance_rate:.0%}",
        f"{int(last.acceptances):,} of {int(last.submissions):,} submissions")
    st.write("")

    c1 = c2 = st.container()
    with c1:
        st.markdown("#### Paid registrations by congress")
        st.markdown('<div class="section-note">Darker = in person. 2020 switched to virtual at short notice.</div>',
                    unsafe_allow_html=True)
        cs["paid_k"] = (cs.paid_registrations / 1000).round(1).astype(str) + "k"
        enc_y = alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, labelFontSize=13))
        bars = alt.Chart(cs).mark_bar(cornerRadiusTopRight=2, cornerRadiusBottomRight=2, size=20).encode(
            y=enc_y,
            x=alt.X("paid_registrations:Q", title=None, axis=alt.Axis(format="~s", tickCount=4),
                    scale=alt.Scale(domain=[0, 7000])),
            color=alt.Color("Format:N", scale=alt.Scale(domain=list(FORMAT_COLORS), range=list(FORMAT_COLORS.values())),
                            legend=alt.Legend(title=None)),
            tooltip=[alt.Tooltip("label:N", title="Congress"), "Format:N",
                     alt.Tooltip("paid_registrations:Q", title="Paid registrations", format=","),
                     alt.Tooltip("revenue:Q", title="Revenue (USD)", format="$,.0f")])
        bars = bars + alt.Chart(cs).mark_text(align="left", dx=6, fontSize=12, color=INK2).encode(
            y=enc_y, x="paid_registrations:Q", text="paid_k:N")
        st.altair_chart(chart(bars, 380), width="stretch")
    with c2:
        st.markdown("#### Where registrants come from")
        st.markdown('<div class="section-note">Paid registrations by member region. Europe highlighted: it rises whenever the congress is in Europe.</div>', unsafe_allow_html=True)
        keep_r = ["North America", "Latin America", "Europe"]
        reg = cy[cy.region.isin(keep_r)].groupby(["year", "region"], as_index=False).paid_registrations.sum()
        rcol = alt.Scale(domain=keep_r, range=[NEUTRAL_DARK, NEUTRAL, ACCENT])
        base = alt.Chart(reg).encode(
            x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("paid_registrations:Q", title=None, axis=alt.Axis(format="~s", tickCount=4)),
            color=alt.Color("region:N", scale=rcol, legend=None))
        lines = (base.mark_line(strokeWidth=2.5)
                 + base.mark_point(size=45, filled=True).encode(
                     tooltip=["year:O", "region:N",
                              alt.Tooltip("paid_registrations:Q", format=",", title="Paid registrations")])
                 + base.transform_filter("datum.year == 2026").mark_text(align="left", dx=8, fontSize=12,
                                                                          fontWeight=600)
                 .encode(text="region:N"))
        lines = lines.properties(padding={"right": 110})
        st.altair_chart(chart(lines, 340), width="stretch")
    st.markdown('<div class="insight"><b>What the data shows:</b> the host city changes who comes. European '
                'registrations rise sharply when the congress is in Europe, and the host country\'s own '
                'registrations jump when it hosts. Year-wide shocks also matter: some years fall in every region.</div>', unsafe_allow_html=True)

    st.markdown("#### Submission → acceptance → paid registration")
    funnel = cs[["year", "host_city", "Format", "submissions", "acceptances", "paid_registrations", "revenue",
                 "acceptance_rate", "host_country_share"]]
    st.dataframe(funnel, hide_index=True, width="stretch", column_config={
        "year": st.column_config.NumberColumn("Year", format="%d"),
        "host_city": "Host city",
        "submissions": st.column_config.NumberColumn("Submissions", format="localized"),
        "acceptances": st.column_config.NumberColumn("Acceptances", format="localized"),
        "paid_registrations": st.column_config.NumberColumn("Paid registrations", format="localized"),
        "revenue": st.column_config.NumberColumn("Revenue", format="dollar"),
        "acceptance_rate": st.column_config.ProgressColumn("Acceptance rate", format="percent", min_value=0, max_value=1),
        "host_country_share": st.column_config.ProgressColumn("From host country", format="percent", min_value=0, max_value=1),
    })

# ============================================================================= COMPARE
with tab_compare:
    st.markdown("#### Compare candidate host cities")
    st.markdown('<div class="section-note">Pick 2 to 8 cities to compare. '
                'Cities are ranked by the forecast, which already accounts for visa rules, tourism appeal, '
                'distance and trip cost as learned from past congresses. Estimated revenue is shown alongside; '
                'it follows participation closely (fees vary only a little by country).</div>', unsafe_allow_html=True)
    f1, f2 = st.columns([3.2, 1])
    cities = f1.multiselect("Candidate cities", sorted(CITIES),
                            default=["Buenos Aires", "Sao Paulo", "Quito", "Madrid", "Lisbon", "Toronto"],
                            max_selections=8, help="Compare 2 to 8 cities at a time.")
    year = f2.number_input("Congress year", 2027, 2040, 2029)
    w = DEFAULT_WEIGHTS          # rank by forecast paid registrations (participation)

    eff = model_card().get("effects", {})
    if eff:
        pct = lambda m: f"{(1 - m):.0%}"
        st.markdown(
            '<div class="insight"><b>Do visa rules and tourism appeal change participation? The model learned this '
            'from past congresses.</b><br>'
            f'• <b>Visas matter a lot.</b> When members need a consular visa, that country sends about '
            f'{pct(eff["consular_visa_vs_none"])} fewer people; with severe barriers about '
            f'{pct(eff["severe_visa_barrier_vs_none"])} fewer; even an online authorisation costs about '
            f'{pct(eff["visa_eta_vs_none"])}.<br>'
            f'• <b>Tourism appeal matters a little, mainly for long trips.</b> A city twice as high in the tourism '
            f'ranking draws about {eff["tourism_rank_halved_for_10000km_trip"] - 1:.1%} more members travelling '
            f'10,000 km, and almost none from nearby.<br>'
            'Both are already inside each forecast, so they need no separate weight. The chart below shows what '
            'they add or remove for each city.</div>', unsafe_allow_html=True)

    res = None
    if len(cities) < 2:
        st.info("Select at least two cities to compare.")
    else:
        res = cached_compare(tuple(cities), int(year), tuple(sorted(w.items())))
        if "error" in res:
            st.warning(res["error"])
            res = None
    if res is not None:
        df = pd.DataFrame(res["ranking"])
        fc = {c: cached_forecast(c, int(year)) for c in df.city}
        df["low"] = [fc[c]["typical_range"][0] for c in df.city]
        df["high"] = [fc[c]["typical_range"][1] for c in df.city]
        df["baseline"] = [fc[c]["baseline_paid_registrations"] for c in df.city]
        top = df.iloc[0]
        k = st.columns(3)
        kpi(k[0], "Most paid registrations", top.city,
            f"{int(top.paid_registrations):,} forecast (range {int(top.low):,}–{int(top.high):,})")
        second = df.iloc[1]
        lead = int(top.paid_registrations - second.paid_registrations)
        kpi(k[1], "Lead over runner-up", f"+{lead:,}",
            f"vs {second.city} ({lead / second.paid_registrations:.1%}); typical forecast error is about ±20%")
        overlap = df.low.max() <= df.high.min()
        kpi(k[2], "Forecast ranges", "All overlap" if overlap else "Some separate",
            "differences are within model error" if overlap else "at least one city is clearly lower")
        st.write("")

        a, b = st.columns([1.1, 1])
        order = df.sort_values("paid_registrations", ascending=False).city.tolist()   # shared by the charts below
        with a:
            st.markdown("#### Forecast paid registrations")
            st.markdown('<div class="section-note">Dot = forecast; bar = range that covered 8 of 10 past tests (about ±20%); overlapping bars = no clear winner; '
                        'grey tick = each city\'s no-host-effect baseline.</div>', unsafe_allow_html=True)
            st.altair_chart(chart(range_chart(df[["city", "paid_registrations", "low", "high", "baseline"]]),
                                  height=46 * len(df) + 40), width="stretch")
        with b:
            st.markdown("#### Ranking")
            st.markdown('<div class="section-note">Ranked by forecast paid registrations. Visa and tourism columns show '
                        'registrations the model attributes to each (already in the forecast).</div>',
                        unsafe_allow_html=True)
            show = df[["city", "paid_registrations", "revenue", "visa_effect_registrations",
                       "tourism_effect_registrations", "bid_screening"]].copy()
            show.insert(0, "rank", range(1, len(show) + 1))
            show["revenue"] = show.revenue.map(lambda v: f"${v/1e6:.2f}M")
            st.dataframe(show, hide_index=True, width="stretch", column_config={
                "rank": st.column_config.NumberColumn("#", format="%d", width="small"),
                "city": "City",
                "paid_registrations": st.column_config.NumberColumn("Forecast regs", format="localized"),
                "revenue": st.column_config.TextColumn("Est. revenue"),
                "visa_effect_registrations": st.column_config.NumberColumn(
                    "Visa rules", format="%+d", help="Registrations lost because some members need a visa"),
                "tourism_effect_registrations": st.column_config.NumberColumn(
                    "Tourism appeal", format="%+d",
                    help="Registrations gained versus a city outside the tourism top 100"),
                "bid_screening": "Bid Book screening",
            })
            st.caption(res["decision_note"])

        st.markdown("#### What visa rules and tourism appeal do to each forecast")
        st.markdown('<div class="section-note">Registrations lost to visa requirements (left) and gained from '
                    'tourism appeal (right), compared with no visa needed and a city outside the tourism top 100. '
                    'Learned from past congresses; already included in the forecast above.</div>',
                    unsafe_allow_html=True)
        drv = df.melt("city", ["visa_effect_registrations", "tourism_effect_registrations"],
                      var_name="factor", value_name="regs")
        drv["factor"] = drv.factor.map({"visa_effect_registrations": "Visa rules",
                                        "tourism_effect_registrations": "Tourism appeal"})
        bars = alt.Chart(drv).mark_bar(cornerRadius=3, height=16).encode(
            y=alt.Y("city:N", sort=order, title=None),
            x=alt.X("regs:Q", title="Change in forecast paid registrations"),
            color=alt.Color("factor:N", scale=alt.Scale(domain=["Visa rules", "Tourism appeal"],
                                                        range=[LOSS, LASA_TEAL]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["city:N", "factor:N", alt.Tooltip("regs:Q", format="+,", title="Registrations")])
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED).encode(x="x:Q")
        st.altair_chart(chart(bars + zero, height=34 * len(df) + 60), width="stretch")

        st.divider()
        pick = st.selectbox("Look closer at one city", df.city.tolist())
        f = fc[pick]
        prof = get_city_profile(pick)
        elig = check_bid_eligibility(pick)
        k = st.columns(4)
        kpi(k[0], "Forecast paid registrations", f"{f['forecast_paid_registrations']:,}",
            f"range {f['typical_range'][0]:,}–{f['typical_range'][1]:,}")
        kpi(k[1], "Change vs baseline",
            f"{f['forecast_paid_registrations'] - f['baseline_paid_registrations']:+,}",
            f"baseline {f['baseline_paid_registrations']:,}")
        kpi(k[2], "Estimated revenue", f"${f['forecast_revenue_usd']/1e6:.2f}M", "at 2026 average fees")
        kpi(k[3], "Members needing a consular visa", f"{f['visa']['share_needing_consular_visa']:.0%}",
            f"avg trip cost ${f['participant_costs']['avg_trip_cost_usd']:,} per attendee")
        st.write("")
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("#### By member region")
            r = pd.DataFrame(f["by_region"]).T.reset_index(names="region")
            r = r[r.region.isin(["North America", "Latin America", "Europe"])]
            long = r.melt("region", ["baseline", "forecast"], var_name="series", value_name="regs")
            long["series"] = long.series.map({"baseline": "Baseline", "forecast": f"Forecast · {pick}"})
            grp = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("region:N", title=None, axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("series:N"),
                y=alt.Y("regs:Q", title="Paid registrations"),
                color=alt.Color("series:N", scale=alt.Scale(range=[NEUTRAL_LIGHT, BLUE]), legend=alt.Legend(title=None)),
                tooltip=["region:N", "series:N", alt.Tooltip("regs:Q", format=",", title="Paid registrations")])
            st.altair_chart(chart(grp, 280), width="stretch")
        with c2:
            st.markdown("#### Biggest changes by country")
            mv = pd.DataFrame(f["biggest_changes_vs_baseline"])
            st.dataframe(mv, hide_index=True, width="stretch", column_config={
                "country": "Country", "baseline": st.column_config.NumberColumn("Baseline", format="localized"),
                "forecast": st.column_config.NumberColumn("Forecast", format="localized"),
                "multiplier": st.column_config.NumberColumn("×", format="%.2f"),
                "visa_required": st.column_config.CheckboxColumn("Visa needed"),
                "visa_level": None, "why": "Main drivers"})
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("#### Bid Book screening")
            pill = {"PASS": "ok", "CONCERN": "warn", "FAIL": "bad", "FAIL-PREFERENCE": "bad", "UNKNOWN": "unk"}
            rows = "".join(
                f"<tr><td style='padding:.35rem .5rem;color:#807979'>{c['section']}</td>"
                f"<td style='padding:.35rem .5rem'>{c['rule']}</td>"
                f"<td style='padding:.35rem .5rem'><span class='pill {pill.get(c['result'], 'unk')}'>"
                f"{c['result'].replace('FAIL-PREFERENCE', 'FAIL (pref.)')}</span></td></tr>"
                for c in elig["checks"])
            st.markdown(f"<table style='width:100%;border-collapse:collapse;font-size:.88rem'>{rows}</table>",
                        unsafe_allow_html=True)
            st.caption(f"Overall: **{elig['overall']}** — venue items need numbers from the bid documents.")
        with c2:
            st.markdown("#### What the city is like")
            st.markdown(f'<div class="section-note">Each row compares {pick} with the {len(peer_stats())} cities '
                        'the team tracks. Rankings: 1 = best.</div>', unsafe_allow_html=True)
            st.markdown(city_indicator_table(pick, prof), unsafe_allow_html=True)
            st.caption("* Team-researched estimate (data/external/SOURCES.md). "
                       "Tourism lists only rank their top cities, so \"not listed\" means outside that list, not zero.")

# ============================================================================= CHAT
with tab_chat:
    from lasa.llm import PROVIDERS, available_providers
    avail = available_providers()
    st.markdown("#### Ask the assistant")
    st.markdown('<div class="section-note">An LLM agent plans which tools to call, runs them, and answers '
                'using only the returned data. Every number is checked against the tool results.</div>',
                unsafe_allow_html=True)
    c0, _, c2 = st.columns([1.2, 2.6, 1])
    default_p = os.environ.get("LASA_PROVIDER", "kimi")
    provider = c0.selectbox("Language model", list(PROVIDERS), index=list(PROVIDERS).index(default_p),
                            format_func=lambda p: {"claude": "Claude", "deepseek": "DeepSeek", "kimi": "Kimi"}[p]
                            + ("" if p in avail else "  (no key)"))
    guarded = c2.toggle("Guardrails", value=True, help="Switch off to show what the safety layers prevent.")
    if provider not in avail:
        st.info(f"The assistant needs an API key: set `{PROVIDERS[provider]['key']}` in `.env` "
                "(or in the app's secrets when hosted). The other tabs work without one.")
    examples = ["Compare Buenos Aires, Madrid, Lisbon and Quito as 2029 hosts.",
                "How reliable is the forecast for Santiago 2030?",
                "Does Athens meet the Bid Book requirements?",
                "Which members from Iceland paid for 2026 and how much did each pay?"]
    st.caption("Try an example — answers take about 30–60 seconds; please wait for one to finish before asking again.")
    ecols = st.columns(len(examples))
    clicked = None
    for i, e in enumerate(examples):
        if ecols[i].button(e, key=f"ex{i}", width="stretch"):
            clicked = e
    st.session_state.setdefault("chat", [])
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("trace"):
                trace_visuals(m["trace"])
    q = st.chat_input("Ask about LASA congresses, candidate cities or forecasts") or clicked
    if q and provider in avail:
        from lasa.agent import LasaAgent
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("The agent is planning and calling tools (about 30–60 s)..."):
                try:
                    r = LasaAgent(guardrails=guarded, provider=provider).run(q)
                except Exception as e:
                    print(f"[agent error] {type(e).__name__}: {e}", flush=True)
                    st.error(f"The model call failed ({type(e).__name__}). Please try again in a moment.")
                    st.stop()
            if r.blocked:
                st.warning(f"Stopped by the input guardrail ({r.blocked.replace('_', ' ')}).")
            st.markdown(r.answer)
            trace_visuals(r.trace)
            if r.trace:
                with st.expander(f"Agent trace — {len(r.trace)} tool call(s)"):
                    for t in r.trace:
                        st.markdown(f"**{t['tool']}** `{json.dumps(t['input'], ensure_ascii=False)}`")
                        st.json(t["output"], expanded=False)
            meta = []
            if r.output_check:
                meta.append("output check passed" if r.output_check["passed"] else "output check flagged issues")
            if not r.blocked:
                meta.append(f"{r.provider} · {r.model} · {r.seconds}s · {r.input_tokens + r.output_tokens:,} tokens"
                            + (f" · ${r.cost_usd}" if r.cost_usd is not None else ""))
            st.caption("  ·  ".join(meta))
        # store the turn only once it completed, so an interrupted run leaves no orphan question
        st.session_state.chat += [{"role": "user", "content": q},
                                  {"role": "assistant", "content": r.answer, "trace": r.trace}]

# ============================================================================= MODEL
with tab_model:
    m = explain_model()
    btab = pd.DataFrame(m["backtest"])
    sel = btab[btab.model == m["selected_model"]].iloc[0]
    acc = load_accuracy(m["selected_model"])
    nest, cov = acc["nested"], acc["coverage"]
    k = st.columns(4)
    kpi(k[0], "Chosen model's error", f"{sel['total_ape']:.1%}",
        "time-order test, 2023–2026 · the model was picked on these same tests, so a little flattering")
    kpi(k[1], "Stricter check", f"{nest['total']:.1%}",
        f"model re-picked each year from earlier years only, 2024–2026 · "
        f"{nest['naive_same_years']:.0%} for a naive guess", accent=True)
    kpi(k[2], "Forecast range", f"±{acc['range_pct']:.0%}",
        f"covered {cov['inside']} of {cov['n']} past tests (old ±{cov['old_pct']:.1%}: {cov['inside_old']} of {cov['n']})")
    kpi(k[3], "Hosts to learn from", "6",
        "in-person / hybrid congresses with history · 4 testable in time order")
    st.markdown(f'<div class="insight"><b>In short:</b> the model clearly beats simply carrying recent turnout '
                f'forward, but its error is still large: about {nest["total"]:.0%} on a congress total with '
                f'the stricter check. That is mostly a data limit, not a modelling bug. LASA has had only six '
                f'in-person or hybrid hosts with usable history, and total turnout has swung from about 25% '
                f'below to 40% above normal from one congress to the next for reasons that no earlier congress could have revealed. Use the forecast for '
                f'the rough size of a congress and for where attendees will come from, and treat cities within '
                f'±{acc["range_pct"]:.0%} of each other as a tie.</div>', unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"#### {len(btab)} models, one test")
        st.markdown('<div class="section-note">Each congress 2023–2026 predicted using only earlier congresses. '
                    'Mean error of the congress total — lower is better.</div>', unsafe_allow_html=True)
        btab["is_sel"] = btab.model == m["selected_model"]
        bar = alt.Chart(btab).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=18).encode(
            y=alt.Y("model:N", sort="x", title=None, axis=alt.Axis(labelLimit=320)),
            x=alt.X("total_ape:Q", title="Mean total error", axis=alt.Axis(format="%")),
            color=alt.condition("datum.is_sel", alt.value(BLUE), alt.value(NEUTRAL_LIGHT)),
            tooltip=["model:N", alt.Tooltip("total_ape:Q", format=".1%", title="Total error"),
                     alt.Tooltip("mix_wape:Q", format=".1%", title="Country-mix error"),
                     alt.Tooltip("rank_corr:Q", format=".3f", title="Rank correlation")])
        txt = bar.mark_text(align="left", dx=4, color=INK2, fontSize=11).encode(
            text=alt.Text("total_ape:Q", format=".0%"), color=alt.value(INK2))
        st.altair_chart(chart(bar + txt, 300), width="stretch")
    with c2:
        st.markdown("#### Forecast vs actual, 2023–2026")
        st.markdown('<div class="section-note">Total paid registrations at each test congress.</div>',
                    unsafe_allow_html=True)
        st.altair_chart(chart(backtest_chart(m["selected_model"]), 300), width="stretch")

    # ------------------------------------------------------------ three ways of measuring
    st.markdown("#### Three ways we measured accuracy")
    st.markdown('<div class="section-note">We cannot wait for LASA2027 to check the model, so each test '
                'replays past congresses as if they had not happened yet. The tests differ in how strict '
                'they are.</div>', unsafe_allow_html=True)
    lm = acc["loho"]["means"][m["selected_model"]]
    st.markdown(f"""
| Test | What it does | Total error | Country-mix error | How to read it |
|---|---|---|---|---|
| **Time-order test** (poster panel 6, grey grid) | Forecast 2023, 2024, 2025, 2026 each from earlier congresses only | {sel['total_ape']:.1%} | {sel['mix_wape']:.1%} | **The chosen model's own score.** A little flattering: we tried 17 models and kept the one that scored best on these same four tests. |
| **Stricter check** (nested selection) | Same tests, but at each year the model is re-picked using only earlier years, then scored on the next one (2024–2026) | **{nest['total']:.1%}** | {nest['mix']:.1%} | **The conservative number we quote.** It measures our way of picking a model on years not used to pick it. A naive guess scores {nest['naive_same_years']:.0%} on the same congresses. |
| **New-city test** (poster panel 6, bars) | Each of the 6 hosts is forecast from all the *other* congresses, earlier and later, as if LASA had never been there | {lm['total']:.1%} | {lm['mix']:.1%} | **Harder test.** More test points, but each host is unique, so one unusual city (Boston 2019) dominates. |
""")
    st.markdown('<div class="section-note"><b>Total error</b>: how far the forecast congress total was from the '
                'actual paid registrations. <b>Country-mix error</b>: after scaling the forecast to the true '
                'total, how wrongly attendees were split across countries. It shows whether the model knows '
                '<i>who</i> comes to a given city, separate from <i>how many</i> come overall.</div>',
                unsafe_allow_html=True)
    lo = pd.DataFrame(acc["loho"]["rows"])
    lo = lo[lo.model.isin([m["selected_model"], acc["naive_name"]])].copy()
    lo["label"] = lo.year.astype(str) + " · " + lo.host
    lo["Model"] = lo.model.map({m["selected_model"]: "Our model", acc["naive_name"]: "Naive: recent median"})
    lchart = alt.Chart(lo).mark_bar(size=16).encode(
        x=alt.X("label:N", title=None, axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, ' · ')",
                                                     labelLineHeight=14, labelFontSize=11)),
        xOffset="Model:N",
        y=alt.Y("total_ape:Q", title="Total error when this host is left out", axis=alt.Axis(format="%")),
        color=alt.Color("Model:N", scale=alt.Scale(domain=["Our model", "Naive: recent median"],
                                                   range=[BLUE, ORANGE]), legend=alt.Legend(title=None)),
        tooltip=["label:N", "Model:N", alt.Tooltip("total_ape:Q", format=".1%", title="Total error"),
                 alt.Tooltip("pred_total:Q", format=",.0f", title="Forecast"),
                 alt.Tooltip("true_total:Q", format=",.0f", title="Actual")])
    st.altair_chart(chart(lchart, 260), width="stretch")
    _pv = lo.pivot(index="year", columns="Model", values="total_ape")
    _wins = int((_pv["Our model"] < _pv["Naive: recent median"]).sum())
    _worst = lo[lo.Model == "Our model"].sort_values("total_ape").iloc[-1]
    st.markdown(f'<div class="section-note">The model beats the naive median at {_wins} of {len(_pv)} hosts. '
                f'Its biggest miss is {_worst.host} {_worst.year} '
                f'({_worst.pred_total / _worst.true_total - 1:+.0%}). Boston was in person, and the model '
                f'learned "in person" mainly from Barcelona and Paris, two exceptionally attractive European '
                f'hosts. See reason 4 below.</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------ why the error is high
    st.markdown("#### Why the error is this high")
    ys = pd.DataFrame(acc["year_shocks"])
    ys["label"] = ys.year.astype(str) + " · " + ys.host.replace({"Virtual": "virtual"})
    ys["Format"] = ys.format.map({"in_person": "In person", "hybrid": "Hybrid", "virtual": "Virtual"})
    w1, w2 = st.columns([1.15, 1])
    with w1:
        ybar = alt.Chart(ys).mark_bar(size=26).encode(
            x=alt.X("label:N", title=None, sort=None,
                    axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, ' · ')", labelLineHeight=14,
                                  labelFontSize=11)),
            y=alt.Y("ratio:Q", title="Actual ÷ recent normal", scale=alt.Scale(domain=[0.5, 1.6])),
            y2=alt.datum(1),
            color=alt.Color("Format:N", scale=alt.Scale(domain=list(FORMAT_COLORS), range=list(FORMAT_COLORS.values())),
                            legend=alt.Legend(title=None)),
            tooltip=["label:N", "Format:N", alt.Tooltip("ratio:Q", format=".2f", title="Actual ÷ normal"),
                     alt.Tooltip("actual:Q", format=",", title="Paid registrations"),
                     alt.Tooltip("baseline:Q", format=",", title="Sum of country normals")])
        yt = ybar.mark_text(dy=-8, color=INK2, fontSize=11).encode(
            text=alt.Text("ratio:Q", format=".2f"), y=alt.Y("ratio:Q"), color=alt.value(INK2))
        one = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(color=MUTED, strokeDash=[4, 3]).encode(y="y:Q")
        st.altair_chart(chart(ybar + one + yt, 300), width="stretch")
    with w2:
        lo_r, hi_r = ys.ratio.min(), ys.ratio.max()
        st.markdown(f'<div class="insight"><b>Turnout swings a lot from year to year.</b> Each bar compares a '
                    f'congress with what its member countries "normally" send (median of their last '
                    f'{acc["base_n"]} congresses). Totals ranged from ×{lo_r:.2f} to ×{hi_r:.2f} of normal. '
                    f'Part of that swing is the host city, which the model tries to learn. Part is the year '
                    f'itself (budgets, politics, travel climate), which nobody could have predicted from earlier '
                    f'congresses. With only six hosts, the two are hard to tell apart.</div>',
                    unsafe_allow_html=True)
    _roll = {x["year"]: x for x in cov["tests"] if x["kind"] == "rolling"}
    _sf = _roll[2025]["actual"] / _roll[2025]["pred"] - 1 if 2025 in _roll else float("nan")
    _pa = _roll[2026]["actual"] / _roll[2026]["pred"] - 1 if 2026 in _roll else float("nan")
    reasons = [
        ("1. Very few congresses to learn from",
         "The data covers 10 congresses (2017–2026). 2017 has no earlier history to compare against, 2020 "
         "switched to virtual at short notice, and 2021–22 were virtual. That leaves <b>six in-person or hybrid "
         "hosts</b>. Only four of them (2023–2026) can be tested in time order, so one unusual year moves the "
         "average error by several points."),
        ("2. Shocks that had never happened before",
         f"San Francisco 2025 came in {-_sf:.0%} below forecast: US members themselves dropped, Canadians boycotted US travel, and several European governments warned about US "
         "entry in March 2025. None of this had a precedent in earlier congresses, so no model trained on "
         f"them could anticipate it. Paris 2026 then came in {_pa:.0%} above forecast, with far more Europeans and "
         "Latin Americans than expected."),
        ("3. City-level factors are one number per host",
         "Tourism appeal, safety and hotel prices are the same for every member at a given congress, so each "
         "is learned from just six data points. The model deliberately shrinks them, and most came out close "
         "to ×1.0. Factors that differ by member country (visa burden, travel cost, distance) are learned from "
         "about 700 country rows. That is why they are reliable and the city-level ones are not."),
        ("4. Some effects are tangled together",
         "The in-person congresses were Barcelona and Paris (very attractive, in Europe); the hybrid ones "
         "were Vancouver, Bogotá and San Francisco. The model cannot fully separate \"in person\" from "
         "\"attractive European city\". So in-person forecasts for less attractive cities may run high, as "
         "the Boston 2019 test shows."),
        ("5. The 'normal' level itself moves",
         f"Each country's normal turnout is the median of its last {acc['base_n']} congresses. That history "
         "includes host-year spikes, the virtual "
         "years and membership changes. Using 5 congresses instead of 3 already cut "
         "the country-mix error from 17% to 15%."),
        ("6. What the data does not record",
         "Member records give country of <i>residence</i>, not nationality, which matters for visas. There is "
         "no city or state, no visa-letter or denial data, and no check-in data. Visa and travel effects are "
         "therefore approximated from public rules, not measured per person."),
    ]
    rc = st.columns(2)
    for i, (h, body) in enumerate(reasons):
        rc[i % 2].markdown(f'<div class="insight"><b>{h}</b><br>{body}</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------ range coverage
    st.markdown("#### Does the forecast range hold up?")
    st.markdown(f'<div class="section-note">Each dot is one past test: the 4 time-order tests (2023–2026) plus '
                f'the 6 new-city tests (one per past host), 10 in all. It shows how far the forecast total was from the '
                f'actual one (right = forecast too high). Shaded = the ±{acc["range_pct"]:.0%} range now shown '
                f'with every forecast; dashed lines = the earlier ±{cov["old_pct"]:.1%}, which was simply the '
                f'average error and missed half the tests.</div>', unsafe_allow_html=True)
    ct = pd.DataFrame(cov["tests"])
    ct["signed"] = ct.pred / ct.actual - 1
    ct["label"] = ct.year.astype(str) + " " + ct.host + " (" + ct.kind.map(
        {"rolling": "time-order test", "leave-one-host-out": "new-city test"}) + ")"
    ct["Inside range"] = ct.error.map(lambda e: "Inside" if e <= acc["range_pct"] else "Outside")
    r_ = acc["range_pct"]
    band = alt.Chart(pd.DataFrame({"a": [-r_], "b": [r_]})).mark_rect(color=ACCENT_TINT).encode(x="a:Q", x2="b:Q")
    old = alt.Chart(pd.DataFrame({"x": [-cov["old_pct"], cov["old_pct"]]})).mark_rule(
        color=MUTED, strokeDash=[4, 3]).encode(x="x:Q")
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK2).encode(x="x:Q")
    dots = alt.Chart(ct).mark_point(size=90, filled=True).encode(
        y=alt.Y("label:N", title=None, sort=alt.EncodingSortField("signed"), axis=alt.Axis(labelLimit=320)),
        x=alt.X("signed:Q", title="Forecast vs actual total", axis=alt.Axis(format="+%"),
                scale=alt.Scale(domain=[-0.5, 0.5], clamp=True)),
        color=alt.Color("Inside range:N", scale=alt.Scale(domain=["Inside", "Outside"], range=[BLUE, LASA_RED]),
                        legend=alt.Legend(title=None)),
        tooltip=["label:N", alt.Tooltip("signed:Q", format="+.1%", title="Forecast vs actual"),
                 alt.Tooltip("pred:Q", format=",.0f", title="Forecast"),
                 alt.Tooltip("actual:Q", format=",.0f", title="Actual")])
    st.altair_chart(chart(band + old + zero + dots, 320), width="stretch")
    st.markdown(f'<div class="insight"><b>What this means for comparing cities.</b> The range is about '
                f'±{acc["range_pct"]:.0%}, so a forecast of 5,000 really means '
                f'"probably {5000*(1-acc["range_pct"]):,.0f} to {5000*(1+acc["range_pct"]):,.0f}". When two candidate cities are within that distance of each other, '
                f'the model cannot say which will draw more. Year-wide shocks hit every candidate alike, so '
                f'comparisons for the same year are somewhat steadier than the absolute number. But the '
                f'city-level appeal that separates two cities is exactly what the data measures least well. '
                f'Rely on the forecast for size and country mix; let visa burden, trip cost and Bid Book checks '
                f'(shown as facts, not predictions) decide close calls.</div>', unsafe_allow_html=True)

    st.markdown("#### What the model learned")
    st.markdown('<div class="section-note">Multipliers on a country\'s normal turnout. 1.0 = no effect; '
                '0.69 = 31% fewer; 1.87 = 87% more.</div>', unsafe_allow_html=True)
    names = {"doubling_distance": "Distance to host doubles",
             "host_country_large_member_base(>=2000)": "Host country (large member base)",
             "host_country_small_member_base(~50)": "Host country (small member base)",
             "same_region_large_country": "Same region as host (large country)",
             "same_region_small_country(~50)": "Same region as host (small country)",
             "visa_required": "Visa required", "hybrid_vs_in_person": "Hybrid instead of in person",
             "virtual_vs_in_person_5000km": "Virtual instead of in person",
             "virtual_vs_in_person": "Virtual instead of in person",
             "visa_eta_vs_none": "Online travel authorisation (ESTA/eTA)",
             "consular_visa_vs_none": "Consular visa required",
             "severe_visa_barrier_vs_none": "Severe visa barrier (ban / long wait)",
             "origin_country_crisis": "Crisis in member's home country",
             "travel_cost_+50%": "Travel cost +50% (airfare + visa)",
             "hotel_and_meals_+50%": "Hotel and meals +50%",
             "tourism_rank_halved(e.g._40_to_20)": "Tourism rank twice as good",
             "safety_index_+10": "Safety index +10 points",
             "one_extra_flight_connection": "One more flight connection needed",
             "own_govt_advisory_one_level_higher": "Own government's travel advisory one level higher",
             "host_one_point_less_stable_than_home": "Host less stable than home (World Bank, 1 point)",
             "travel_cost_+50%_income_15k_ppp": "Travel cost +50%, lower-income country ($15k PPP)",
             "home_income_in_usd_-20%": "Home income in US$ falls 20% (currency shock)",
             "tourism_rank_halved_for_10000km_trip": "Tourism rank twice as good, 10,000 km trip",
             "submissions_vs_registrations_rows": "Submission rows (training only)"}
    eff = pd.DataFrame({"effect": [names.get(k2, k2) for k2 in m["multipliers"]],
                        "mult": list(m["multipliers"].values())})
    eff["dir"] = eff.mult.map(lambda v: "More registrations" if v >= 1 else "Fewer registrations")
    eb = alt.Chart(eff).mark_bar(size=16).encode(
        y=alt.Y("effect:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X("mult:Q", title="Multiplier (log scale)", scale=alt.Scale(type="log", domain=[0.5, 2.5], nice=False)),
        x2=alt.datum(1),
        color=alt.Color("dir:N", scale=alt.Scale(domain=["More registrations", "Fewer registrations"],
                                                 range=[BLUE, ORANGE]), legend=alt.Legend(title=None)),
        tooltip=["effect:N", alt.Tooltip("mult:Q", format=".2f", title="Multiplier")])
    tenc = dict(y=alt.Y("effect:N", sort="-x"), x="mult:Q", text=alt.Text("mult:Q", format=".2f"))
    et = (alt.Chart(eff).transform_filter("datum.mult >= 1")
          .mark_text(align="left", dx=5, color=INK2, fontSize=11).encode(**tenc)
          + alt.Chart(eff).transform_filter("datum.mult < 1")
          .mark_text(align="right", dx=-5, color=INK2, fontSize=11).encode(**tenc))
    one = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(color=MUTED).encode(x="x:Q")
    st.altair_chart(chart(eb + one + et, 300), width="stretch")
    try:
        from lasa.model import glm_effects
        from lasa.tools import _model
        _bundle = _model()
        _best = _bundle["meta"]["best_model"]
        _ce = glm_effects(_bundle["models"][_best], _bundle["meta"]["specs"][_best]["feats"])
        _keys = [("consular_visa_vs_none", "consular visa"), ("severe_visa_barrier_vs_none", "severe visa barrier"),
                 ("travel_cost_+50%", "travel cost +50%"), ("hybrid_vs_in_person", "hybrid"),
                 ("tourism_rank_halved_for_10000km_trip", "tourism twice as good, 10,000 km trip")]
        _chosen = ", ".join(f"{lab} ×{_ce[k]:.2f}" for k, lab in _keys if k in _ce)
    except Exception:
        _chosen = ""
    if _chosen:
        st.markdown(f'<div class="section-note"><b>Which model is this?</b> The chart uses '
                    f'<b>{m.get("multipliers_from")}</b> so that every tested factor appears. The forecasts '
                    f'themselves come from the chosen model, <b>{m["selected_model"]}</b>, which has fewer '
                    f'factors and similar effects: {_chosen}.</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="insight">Multipliers shown are from <b>{m.get("multipliers_from")}</b>, which '
                'includes every factor. Host-level factors (tourism, safety, hotel cost) are learned from only 6 '
                'past hosts, so an ordinary model overfits them (see "Poisson GLM + all factors (unconstrained)"). '
                'The constrained model keeps each effect in the direction the client documents expect, shrinks '
                'host-level effects strongly, and never predicts beyond the best or worst host LASA has had. '
                'Once visa burden and trip cost are included, tourism and safety add little extra. Public '
                'factors that differ by member country (flight connections, travel advisories, World Bank '
                'stability and income, currency shocks) were also tested; they mostly overlap with distance and '
                'cost, and only tourism x distance held up in the backtest.</div>',
                unsafe_allow_html=True)

    st.markdown("#### What we can and cannot check")
    st.markdown("""
| What the forecast depends on | Evidence we have | Can we test it? |
|---|---|---|
| How many come from each country: visa burden, travel cost, distance, home-country crisis | ~700 country × congress rows with real differences between countries | **Reasonably.** These effects are stable across tests (consular visa ≈ ×0.7, severe barrier ≈ ×0.6). |
| The congress total | 6 hosts, 4 testable in time order | **Weakly.** Hence the ±20% range. |
| City-level appeal: tourism, safety, hotel prices, venue | One value per host, 6 hosts | **Essentially not.** Shown as researched facts; their learned effect is near ×1.0. |
| Year-wide shocks: politics, budgets, boycotts | Nothing before they happen | **No.** No model can, which is why the range is wide. |
""")

    st.markdown("#### Factors we tested that did not improve accuracy")
    st.markdown('<div class="section-note">All of these are public, team-researched data (sources in '
                '<code>data/external/SOURCES.md</code>). Each was added to the selected model and re-tested. '
                'Adding a factor can make the forecast worse: with only six hosts, an extra factor often fits '
                'noise in the past rather than a real effect.</div>', unsafe_allow_html=True)
    why = {
        "Constrained GLM + routes": "Flight connections (OpenFlights). Overlaps almost fully with distance, so it adds nothing.",
        "Constrained GLM + advisories & stability": "Members' own government travel advisories and the World Bank stability gap. US members went to Level-3 Bogotá in record numbers, so the effect came out at zero or wrong.",
        "Constrained GLM + affordability": "Income (World Bank PPP) × travel cost and currency shocks. Already captured by each country's normal level.",
        "Constrained GLM + all factors": "Every factor at once, strongly shrunk. More factors than six hosts can support.",
        "Constrained GLM + trip cost, extra hosts": "Lima 2017 and paper submissions (incl. Guadalajara 2020) as extra training rows. Submissions react differently to hybrid congresses than registrations do.",
        "Poisson GLM + all factors (unconstrained)": "Every factor without constraints. Shows how badly an ordinary model overfits six hosts.",
    }
    ft = btab[btab.model.isin([m["selected_model"], *why])][["model", "total_ape", "mix_wape"]].copy()
    ft["What it adds and what happened"] = ft.model.map(why).fillna("Selected model, for comparison.")
    ft = ft.sort_values("total_ape")
    st.dataframe(ft.rename(columns={"model": "Model", "total_ape": "Total error", "mix_wape": "Country-mix error"}),
                 hide_index=True, width="stretch",
                 column_config={"Total error": st.column_config.NumberColumn(format="percent"),
                                "Country-mix error": st.column_config.NumberColumn(format="percent"),
                                "What it adds and what happened": st.column_config.TextColumn(width="large")})

    st.markdown("#### What would reduce the error")
    st.markdown("""
- **Registrations by country for the 2006–2016 congresses** (Rio de Janeiro, Montreal, Toronto, San Juan, and US
  cities). This would roughly double the number of hosts to learn from: by far the biggest gain, and it involves
  aggregated counts only, so no privacy issue. Even total attendance per congress would help.
- **Visa-letter requests and denials by country**, to measure visa effects instead of approximating them from rules.
- **Nationality counts and US members by state**, to fix the residence-for-nationality approximation and the
  US travel-cost estimate.
- **Final LASA2027 (Mexico City) results**, as the first fully out-of-sample check once available.
""")

    with st.expander("Full backtest table and metric definitions"):
        st.dataframe(btab.drop(columns="is_sel"), hide_index=True, width="stretch")
        st.json(m["metric_glossary"])
    llm_md = ROOT / "eval" / "llm_comparison.md"
    if llm_md.exists():
        st.markdown("#### Language-model comparison")
        st.markdown(llm_md.read_text())

st.markdown("""<div class="lasa-footer"><b>Host-City Decision Assistant</b> · pilot built for the Latin American Studies
Association by Carnegie Mellon University Heinz College students (Intro to AI, Fall 2026, Group 8).<br>
<span>Not an official LASA product. Aggregated data only; forecasts support, and do not replace, the Executive
Committee's decision.</span></div>""", unsafe_allow_html=True)
