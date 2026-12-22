"""Smart Industrial Predictive Maintenance: interactive Streamlit dashboard.

Pages
-----
Overview         : all four trained models at a glance + choose an industry
Automotive       : SCANIA truck component repair, AI4I machine failure and failure type
Food processing  : cooling tunnel failure

Run from the project folder with:  streamlit run app.py
"""
import base64
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import DATASETS, report_dir, REPORTS_DIR
from src.predict import (
    RISK_LEVELS, get_risk, input_columns, load_model, predict_binary, predict_multiclass,
)

st.set_page_config(page_title="Smart Industrial Predictive Maintenance",
                   page_icon="🛠️", layout="wide")

# ===================== Colour system =====================
# One colour per model. The same colour is used on the cards, the chart and the section headers.
NAVY, INK, MUTED, PAPER, LINE = "#14202E", "#1F2A37", "#5B6776", "#F3F5F8", "#DDE3EA"
AMBER, STEEL, INDIGO, TEAL = "#D9822B", "#2F6DA3", "#5C5BA8", "#16897D"
LOW, MED, HIGH = "#2E8B57", "#E0A100", "#C8443A"
LEVEL_COLORS = {"Low": LOW, "Medium": MED, "High": HIGH}

INFO = {
    "scania": {
        "title": "Truck component repair", "short": "SCANIA trucks", "color": AMBER, "art": "truck",
        "dataset": "SCANIA Component X", "data": "Real data",
        "task": "Will Component X of a heavy truck need a repair during the study period?",
    },
    "ai4i": {
        "title": "Machine failure", "short": "AI4I machine", "color": STEEL, "art": "machine",
        "dataset": "AI4I 2020 (milling machine)", "data": "Synthetic data",
        "task": "Will this machine fail? Yes or no, with a failure probability.",
    },
    "ai4i_failure_type": {
        "title": "Failure type", "short": "AI4I failure type", "color": INDIGO, "art": "gear",
        "dataset": "AI4I 2020 (milling machine)", "data": "Synthetic data",
        "task": "If the machine fails, which kind of failure is the most likely cause?",
    },
    "food": {
        "title": "Cooling tunnel failure", "short": "Food tunnel", "color": TEAL, "art": "tunnel",
        "dataset": "Food manufacturing cooling tunnel", "data": "Simulated data",
        "task": "Will the cooling tunnel fail? Yes or no, with a failure probability.",
    },
}
FAILURE_MODES = {
    "HDF": "Heat dissipation failure",
    "OSF": "Overstrain failure",
    "PWF": "Power failure",
    "TWF": "Tool wear failure",
}

# ===================== Navigation state =====================
NAV_LABELS = {"Overview": "🏠  Overview", "Automotive": "🚚  Automotive", "Food processing": "🥫  Food processing"}
if "nav" not in st.session_state:
    st.session_state["nav"] = "Overview"
ACTIVE_NAV = {"Overview": "#8DB4DB", "Automotive": AMBER, "Food processing": "#3FC1B1"}[st.session_state["nav"]]

# ===================== Styling =====================
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp td, .stApp th, .stApp button, .stApp input {{
    font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif;
}}
.stApp {{ background: {PAPER}; color: {INK}; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label {{ color: {INK}; }}
.block-container {{ padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1180px; }}

/* sidebar */
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #E6ECF3; }}
.side-title {{ font-size: 1.15rem; font-weight: 700; margin-bottom: 2px; color: #FFFFFF; }}
.side-note {{ font-size: .82rem; line-height: 1.45; color: #B9C4D2; }}
.dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:8px; }}

/* hero band and the four-colour strip */
.hero {{ background: {NAVY}; border-radius: 12px 12px 0 0; padding: 26px 30px 20px 30px; }}
.hero h1 {{ color: #FFFFFF; font-size: 1.9rem; font-weight: 700; margin: 0 0 6px 0; }}
.hero p {{ color: #B9C4D2; font-size: 1rem; margin: 0; max-width: 760px; }}
.strip {{ display:grid; grid-template-columns: repeat(4, 1fr); height: 7px; margin-bottom: 22px;
          border-radius: 0 0 12px 12px; overflow: hidden; }}
.band {{ border-radius: 12px; padding: 22px 28px; margin-bottom: 18px; }}
.band h2 {{ color: #FFFFFF !important; margin: 0 0 4px 0; font-size: 1.6rem; }}
.band p {{ color: rgba(255,255,255,.92) !important; margin: 0; }}

/* model cards */
.card {{ background: #FFFFFF; border: 1px solid {LINE}; border-left: 7px solid var(--c);
         border-radius: 10px; padding: 16px 18px 14px 18px; margin-bottom: 14px; min-height: 236px; }}
.card h4 {{ margin: 0 0 3px 0; font-size: 1.08rem; font-weight: 700; color: {INK} !important; }}
.card .sub {{ color: {MUTED}; font-size: .88rem; line-height: 1.4; margin: 0 0 8px 0; }}
.badge {{ display:inline-block; font-size:.74rem; font-weight:600; padding:2px 9px; border-radius:20px;
          background: var(--c); color:#FFFFFF; margin-right:6px; }}
.badge.plain {{ background:#EEF1F5; color:{MUTED}; }}
.mrow {{ display:grid; grid-template-columns: repeat(3, 1fr); gap:8px; margin-top:12px; }}
.m {{ background:{PAPER}; border-radius:8px; padding:8px 10px; }}
.m b {{ display:block; font-size:1.3rem; color:{INK}; }}
.m span {{ font-size:.76rem; color:{MUTED}; }}

/* choose-industry cards */
.choose {{ background:#FFFFFF; border:1px solid {LINE}; border-top:8px solid var(--c);
           border-radius:10px; padding:18px 20px 12px 20px; }}
.choose h3 {{ margin:0 0 6px 0; font-size:1.3rem; }}
.choose p {{ color:{MUTED}; font-size:.92rem; margin:0 0 8px 0; }}
.choose ul {{ margin:0 0 6px 0; padding-left:18px; }}
.choose li {{ font-size:.92rem; margin-bottom:3px; }}
.st-key-open_auto button {{ background:#B8661A; border:0; }}
.st-key-open_food button {{ background:{TEAL}; border:0; }}
.st-key-open_auto button *, .st-key-open_food button * {{ color:#FFFFFF !important; }}
div[data-testid="stButton"], div[data-testid="stDownloadButton"] {{ width:100%; }}
.stButton > button, .stDownloadButton > button {{ width:100%; border-radius:8px; font-weight:600; }}

/* prediction meter */
.meter-card {{ background:#FFFFFF; border:1px solid {LINE}; border-radius:10px; padding:18px 20px 14px 20px; margin-bottom:18px; }}
.meter-num {{ font-size:2.6rem; font-weight:700; line-height:1; }}
.meter-cap {{ color:{MUTED}; font-size:.9rem; margin-left:10px; }}
.meter {{ position:relative; height:14px; border-radius:7px; margin:18px 0 6px 0; }}
.needle {{ position:absolute; top:-5px; width:4px; height:24px; background:{NAVY}; border-radius:2px;
           transform:translateX(-50%); }}
.meter-scale {{ display:flex; justify-content:space-between; font-size:.78rem; color:{MUTED}; }}
.tile {{ background:#FFFFFF; border:1px solid {LINE}; border-radius:10px; padding:12px 16px; margin-bottom:10px; }}
.tile span {{ display:block; font-size:.8rem; color:{MUTED}; }}
.tile b {{ font-size:1.35rem; }}
.callout {{ background:#FFFFFF; border:1px solid {LINE}; border-left:7px solid var(--c);
            border-radius:10px; padding:12px 16px; margin-top:12px; margin-bottom:22px; }}
.callout b {{ color:{INK}; }}
.bar-row {{ margin-bottom:10px; }}
.bar-label {{ display:flex; justify-content:space-between; font-size:.9rem; margin-bottom:3px; }}
.bar-track {{ background:#E6EAF0; border-radius:6px; height:12px; overflow:hidden; }}
.bar-fill {{ height:12px; border-radius:6px; }}
/* ---------- pictures ---------- */
.pic {{ border-radius:10px; overflow:hidden; line-height:0; }}
.pic img {{ width:100%; aspect-ratio:8 / 5; object-fit:cover; display:block; }}
.card-top {{ display:flex; gap:14px; align-items:center; margin-bottom:8px; }}
.card-top .pic {{ flex:0 0 128px; }}
.card-top .txt {{ flex:1; min-width:0; }}
.hero {{ display:flex; align-items:center; justify-content:space-between; gap:24px; }}
.hero-pics {{ display:flex; gap:10px; flex:0 0 auto; }}
.hero-pics .pic {{ width:92px; box-shadow:0 0 0 2px rgba(255,255,255,.14); }}
.band {{ display:flex; align-items:center; justify-content:space-between; gap:20px; }}
.band-pics {{ display:flex; gap:10px; flex:0 0 auto; }}
.band-pics .pic {{ width:112px; box-shadow:0 0 0 2px rgba(255,255,255,.35); }}
.choose .pics {{ display:flex; gap:10px; margin-bottom:14px; }}
.choose .pics .pic {{ flex:1; }}
.side-brand {{ display:flex; align-items:center; gap:12px; margin-bottom:8px; }}
.side-brand img {{ width:42px; height:42px; border-radius:11px; }}
@media (max-width: 760px) {{ .hero-pics, .band-pics {{ display:none; }} }}

/* ---------- sidebar navigation: radio circles hidden, every option is a box ---------- */
section[data-testid="stSidebar"] div[data-testid="stRadioGroup"],
section[data-testid="stSidebar"] div[role="radiogroup"] {{ display:flex; flex-direction:column; gap:10px; width:100%; }}
section[data-testid="stSidebar"] div[data-testid="stRadioGroup"] > div {{ width:100%; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"],
section[data-testid="stSidebar"] label[data-baseweb="radio"] {{
    display:flex; width:100%; box-sizing:border-box; padding:13px 16px; margin:0; cursor:pointer;
    background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.16); border-radius:12px;
    transition:border-color .25s ease, background-color .25s ease, box-shadow .25s ease, transform .25s ease;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child,
section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {{ display:none; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p,
section[data-testid="stSidebar"] label[data-baseweb="radio"] p {{ font-weight:600; font-size:.98rem; margin:0; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover,
section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover {{
    border-color:#8DB4DB; background:rgba(141,180,219,.13); transform:translateX(4px);
    box-shadow:0 0 0 1px rgba(141,180,219,.55), 0 0 16px rgba(141,180,219,.28);
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked),
section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {{
    border-color:{ACTIVE_NAV}; background:{ACTIVE_NAV}33; box-shadow:0 0 0 1px {ACTIVE_NAV}, 0 0 18px {ACTIVE_NAV}55;
}}

/* ---------- hover effects and border transitions ---------- */
.card, .choose, .tile, .meter-card, .callout, .m, .pic, .side-brand img {{
    transition:transform .25s ease, box-shadow .25s ease, border-color .25s ease, background-color .25s ease;
}}
.card:hover, .choose:hover {{ transform:translateY(-4px); box-shadow:0 14px 28px rgba(20,32,46,.15); border-color:var(--c); }}
.tile:hover, .meter-card:hover {{ transform:translateY(-2px); box-shadow:0 9px 22px rgba(20,32,46,.11); border-color:#9FB0C3; }}
.callout:hover {{ transform:translateY(-2px); box-shadow:0 9px 22px rgba(20,32,46,.11); border-color:var(--c); }}
.m:hover {{ background:#E7ECF2; transform:translateY(-2px); }}
.pic:hover {{ transform:scale(1.04); }}
.stButton > button, .stDownloadButton > button {{
    transition:transform .2s ease, box-shadow .2s ease, border-color .2s ease, filter .2s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    transform:translateY(-2px); box-shadow:0 9px 20px rgba(20,32,46,.2); filter:brightness(1.07);
}}
.stTabs [data-baseweb="tab"] {{ transition:background-color .2s ease, color .2s ease; border-radius:8px 8px 0 0; }}
.stTabs [data-baseweb="tab"]:hover {{ background:rgba(20,32,46,.06); }}
@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{ transition:none !important; animation:none !important; transform:none !important; }}
}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(markup):
    """Render HTML. Leading spaces and blank lines are removed so markdown does not treat it as code."""
    lines = [line.strip() for line in markup.splitlines() if line.strip()]
    st.markdown("\n".join(lines), unsafe_allow_html=True)


def wide(widget, *args, **kwargs):
    """Call a button widget at full width (falls back for older Streamlit versions)."""
    try:
        return widget(*args, width="stretch", **kwargs)
    except TypeError:
        return widget(*args, **kwargs)


# ===================== Pictures =====================
# Every picture is a small flat illustration drawn in code, so the app needs no image files.
# To use your own photos, put files named truck, machine, failure, food or sensor
# (.jpg, .jpeg, .png or .webp) in an "assets" folder next to app.py. They replace the drawings.
ASSET_DIR = Path(__file__).resolve().parent / "assets"
ASSET_NAMES = {"truck": "truck", "machine": "machine", "gear": "failure", "tunnel": "food", "sensor": "sensor"}
INK_DARK = "#1F2A37"


def mix(hex_color, amount):
    """Blend a colour with white (0 = same colour, 1 = white)."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return "#{:02X}{:02X}{:02X}".format(*(round(v + (255 - v) * amount) for v in (r, g, b)))


def art_svg(kind, color):
    """Flat illustration (160 x 100) of a truck, machine, gear, cooling tunnel or sensor dial."""
    light, pale = mix(color, 0.86), mix(color, 0.62)
    if kind == "truck":
        inner = f"""
<rect x="6" y="76" width="148" height="4" rx="2" fill="{INK_DARK}" opacity=".18"/>
<rect x="12" y="26" width="88" height="46" rx="5" fill="{color}"/>
<rect x="12" y="26" width="88" height="9" rx="4" fill="{INK_DARK}" opacity=".16"/>
<rect x="22" y="42" width="68" height="3" rx="1.5" fill="#fff" opacity=".55"/>
<rect x="22" y="50" width="52" height="3" rx="1.5" fill="#fff" opacity=".4"/>
<path d="M104 38h26l17 19v15h-43z" fill="{INK_DARK}"/>
<path d="M110 43h17l11 13h-28z" fill="{pale}"/>
<rect x="141" y="62" width="8" height="5" rx="2" fill="#F2C94C"/>
<g fill="{INK_DARK}"><circle cx="32" cy="74" r="10"/><circle cx="56" cy="74" r="10"/><circle cx="124" cy="74" r="10"/></g>
<g fill="#fff"><circle cx="32" cy="74" r="4"/><circle cx="56" cy="74" r="4"/><circle cx="124" cy="74" r="4"/></g>
"""
    elif kind == "machine":
        inner = f"""
<rect x="24" y="80" width="112" height="8" rx="3" fill="{INK_DARK}"/>
<rect x="104" y="14" width="22" height="68" rx="4" fill="{color}"/>
<rect x="60" y="14" width="66" height="18" rx="4" fill="{color}"/>
<rect x="60" y="14" width="66" height="5" rx="2.5" fill="{INK_DARK}" opacity=".16"/>
<rect x="75" y="32" width="12" height="16" rx="2" fill="{INK_DARK}"/>
<path d="M77 48h8l-4 14z" fill="#9AA7B5"/>
<rect x="40" y="68" width="76" height="10" rx="2" fill="{INK_DARK}" opacity=".85"/>
<rect x="60" y="60" width="40" height="9" rx="2" fill="#fff" stroke="{color}" stroke-width="2"/>
<g stroke="#F2C94C" stroke-width="2" stroke-linecap="round"><path d="M70 62l-6-5"/><path d="M82 66l0-6"/><path d="M92 62l6-5"/></g>
<circle cx="115" cy="48" r="5" fill="#fff" opacity=".8"/>
"""
    elif kind == "gear":
        teeth = "".join(f'<rect x="-5" y="-31" width="10" height="12" rx="2" fill="{color}" transform="rotate({a})"/>'
                        for a in range(0, 360, 45))
        inner = f"""
<g transform="translate(62 52)">{teeth}
<circle r="25" fill="{color}"/><circle r="11" fill="{light}"/><circle r="4" fill="{color}"/></g>
<path d="M118 22l24 42h-48z" fill="#F2C94C" stroke="{INK_DARK}" stroke-width="3" stroke-linejoin="round"/>
<rect x="116.5" y="34" width="3" height="14" rx="1.5" fill="{INK_DARK}"/><circle cx="118" cy="55" r="2.3" fill="{INK_DARK}"/>
"""
    elif kind == "sensor":
        ticks = "".join(f'<rect x="-1.5" y="-33" width="3" height="7" rx="1.5" fill="{INK_DARK}" opacity=".55" transform="rotate({a})"/>'
                        for a in range(-60, 61, 30))
        inner = f"""
<g transform="translate(58 66)"><path d="M-38 0a38 38 0 0 1 76 0z" fill="#fff" stroke="{color}" stroke-width="4"/>
{ticks}<path d="M0 0L17 -24" stroke="{INK_DARK}" stroke-width="3" stroke-linecap="round"/><circle r="5" fill="{color}"/></g>
<rect x="112" y="16" width="14" height="52" rx="7" fill="#fff" stroke="{INK_DARK}" stroke-width="3"/>
<rect x="117" y="38" width="4" height="30" rx="2" fill="{color}"/><circle cx="119" cy="74" r="10" fill="{color}" stroke="{INK_DARK}" stroke-width="3"/>
<rect x="134" y="26" width="12" height="3" rx="1.5" fill="{INK_DARK}" opacity=".5"/><rect x="134" y="38" width="9" height="3" rx="1.5" fill="{INK_DARK}" opacity=".5"/>
"""
    else:  # cooling tunnel
        flakes = "".join(f'<path d="M0 -13V13" stroke="#fff" stroke-width="2.4" stroke-linecap="round" transform="rotate({a})"/>'
                         for a in (0, 60, 120))
        inner = f"""
<rect x="20" y="20" width="120" height="50" rx="12" fill="{color}"/>
<rect x="29" y="30" width="102" height="34" rx="7" fill="{INK_DARK}" opacity=".88"/>
<g transform="translate(80 47)">{flakes}<circle r="2.6" fill="#fff"/></g>
<rect x="4" y="64" width="152" height="8" rx="4" fill="{INK_DARK}"/>
<g fill="#fff"><circle cx="12" cy="68" r="2"/><circle cx="148" cy="68" r="2"/></g>
<rect x="10" y="53" width="16" height="11" rx="3" fill="#F2C94C"/>
<rect x="134" y="53" width="16" height="11" rx="3" fill="#F2C94C"/>
"""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 100">'
            f'<rect width="160" height="100" rx="10" fill="{light}"/>{inner}</svg>')


def logo_svg(color):
    teeth = "".join(f'<rect x="-3.5" y="-17" width="7" height="8" rx="1.5" fill="#fff" transform="rotate({a})"/>'
                    for a in range(0, 360, 45))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><rect width="48" height="48" rx="12" fill="{color}"/>'
            f'<g transform="translate(24 24)">{teeth}<circle r="12" fill="#fff"/><circle r="5.5" fill="{color}"/></g></svg>')


@lru_cache(maxsize=None)
def picture(kind, color, alt=""):
    """A picture panel: your photo from the assets folder if it exists, otherwise the drawn illustration."""
    for suffix in (".jpg", ".jpeg", ".png", ".webp"):
        path = ASSET_DIR / f"{ASSET_NAMES[kind]}{suffix}"
        if path.exists():
            mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else f"image/{suffix[1:]}"
            data = base64.b64encode(path.read_bytes()).decode()
            break
    else:
        mime, data = "image/svg+xml", base64.b64encode(art_svg(kind, color).encode()).decode()
    return f'<div class="pic"><img src="data:{mime};base64,{data}" alt="{alt}"></div>'


# ===================== Cached loaders =====================
@st.cache_resource(show_spinner="Loading model...")
def get_model(name):
    """Load a saved pipeline only once."""
    return load_model(name)


@st.cache_data
def load_results(name):
    path = report_dir(name) / "test_results.csv"
    return pd.read_csv(path, index_col=0) if path.exists() else None


@st.cache_data
def load_baseline(name):
    path = report_dir(name) / "baseline_cv.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_resource
def scania_profile():
    """Typical values, categories and the most important sensors of the SCANIA pipeline."""
    model = get_model("scania")
    prep = model.named_steps["prep"]
    num_cols, cat_cols = list(prep.transformers_[0][2]), list(prep.transformers_[1][2])
    num_pipe, cat_pipe = prep.named_transformers_["num"], prep.named_transformers_["cat"]
    median = dict(zip(num_cols, num_pipe.named_steps["impute"].statistics_))
    mean = dict(zip(num_cols, num_pipe.named_steps["scale"].mean_))
    std = dict(zip(num_cols, num_pipe.named_steps["scale"].scale_))
    common = dict(zip(cat_cols, cat_pipe.named_steps["impute"].statistics_))
    options = {c: list(k) for c, k in zip(cat_cols, cat_pipe.named_steps["encode"].categories_)}
    names = prep.get_feature_names_out()
    importance = pd.Series(model.named_steps["model"].feature_importances_, index=names)
    numeric_importance = importance[[n for n in names if n.startswith("num__")]]
    top = [n[len("num__"):] for n in numeric_importance.sort_values(ascending=False).index[:6]]
    return {"median": median, "mean": mean, "std": std, "common": common,
            "options": options, "top": top, "spec_cols": cat_cols, "num_cols": num_cols}


# ===================== Small HTML builders =====================
def headline_metrics(name):
    """Three headline test-set numbers for a model card."""
    results = load_results(name)
    if results is None:
        return []
    if DATASETS[name]["task"] == "binary":
        keys = [("f1", "F1"), ("recall", "Recall"), ("roc_auc", "ROC-AUC")]
    else:
        keys = [("f1_macro", "Macro F1"), ("recall_macro", "Macro recall"), ("accuracy", "Accuracy")]
    return [(label, results.loc[key, "Test"]) for key, label in keys if key in results.index]


def model_card(name):
    info = INFO[name]
    metrics = "".join(f'<div class="m"><b>{value:.2f}</b><span>{label}</span></div>'
                      for label, value in headline_metrics(name))
    return f"""
    <div class="card" style="--c:{info['color']}">
      <div class="card-top">{picture(info['art'], info['color'], info['title'])}
        <div class="txt"><h4>{info['title']}</h4><p class="sub">{info['task']}</p></div></div>
      <span class="badge">{info['data']}</span><span class="badge plain">{info['dataset']}</span>
      <div class="mrow">{metrics}</div>
    </div>
    """


def meter_html(probability, level, noun):
    """Probability bar with Low / Medium / High zones and a needle."""
    medium_from, high_from = RISK_LEVELS[1][0] * 100, RISK_LEVELS[0][0] * 100
    zones = (f"linear-gradient(90deg, {LOW} 0 {medium_from}%, {MED} {medium_from}% {high_from}%, "
             f"{HIGH} {high_from}% 100%)")
    return f"""
    <div class="meter-card">
      <div><span class="meter-num" style="color:{LEVEL_COLORS[level]}">{probability:.1f}%</span>
           <span class="meter-cap">estimated {noun} probability</span></div>
      <div class="meter" style="background:{zones}"><div class="needle" style="left:{probability}%"></div></div>
      <div class="meter-scale"><span>Low</span><span>Medium from {medium_from:.0f}%</span>
           <span>High from {high_from:.0f}%</span></div>
    </div>
    """


def section_band(title, text, color, arts=()):
    pictures = "".join(picture(kind, tint, title) for kind, tint in arts)
    html(f'<div class="band" style="background:{color}"><div class="band-text"><h2>{title}</h2><p>{text}</p></div>'
         f'<div class="band-pics">{pictures}</div></div>')


# ===================== Result widgets =====================
def show_binary(result, noun):
    """Probability meter, prediction, risk level and the maintenance action."""
    left, right = st.columns([3, 2])
    with left:
        html(meter_html(result["probability"], result["risk_level"], noun))
    with right:
        expected = "Expected" if result["failure"] == "Yes" else "Not expected"
        html(f'<div class="tile"><span>Model prediction</span><b>{noun.capitalize()} {expected.lower()}</b></div>')
        html(f'<div class="tile"><span>Risk level</span>'
             f'<b style="color:{LEVEL_COLORS[result["risk_level"]]}">{result["risk_level"]}</b></div>')
    html(f'<div class="callout" style="--c:{LEVEL_COLORS[result["risk_level"]]}">'
         f'<b>Maintenance action:</b> {result["action"]}</div>')


def show_failure_type(result, color):
    """Bars with the probability of each failure type."""
    rows = ""
    for code, probability in result["probabilities"].items():
        rows += (f'<div class="bar-row"><div class="bar-label"><span>{FAILURE_MODES.get(code, code)} ({code})</span>'
                 f'<b>{probability:.1f}%</b></div><div class="bar-track">'
                 f'<div class="bar-fill" style="width:{probability}%;background:{color}"></div></div></div>')
    top = result["prediction"]
    html(f'<div class="meter-card"><b>If this machine fails, the most likely cause is '
         f'{FAILURE_MODES.get(top, top).lower()}.</b><div style="height:12px"></div>{rows}</div>')


def model_quality(name, extra_figures=None):
    """Tabs with the saved test results, model comparison and confusion matrix."""
    tab_names = ["Test results", "Model comparison", "Confusion matrix"]
    if extra_figures:
        tab_names.append("Data exploration")
    tabs = st.tabs(tab_names)

    with tabs[0]:
        results = load_results(name)
        if results is not None:
            st.dataframe(results.style.format("{:.3f}"))
            st.caption("CV (train) is the cross-validation score of the best settings found by GridSearchCV. "
                       "Test is the score on the held-out test set, used once at the end.")
    with tabs[1]:
        baseline = load_baseline(name)
        if baseline is not None:
            st.dataframe(baseline.set_index("model").style.format("{:.3f}"))
            st.caption("5-fold cross-validation on the training data. The Dummy model always predicts the "
                       "most common class, so it shows the score that has to be beaten.")
    with tabs[2]:
        image = report_dir(name) / "confusion_matrix.png"
        if image.exists():
            st.image(str(image), width=430)
    if extra_figures:
        with tabs[3]:
            files = sorted(extra_figures.glob("*.png"))
            columns = st.columns(2)
            for i, file in enumerate(files):
                columns[i % 2].image(str(file), caption=file.stem[3:].replace("_", " "))


def batch_scoring(name, template, defaults=None):
    """Score many records at once from an uploaded CSV file and download the result."""
    model = get_model(name)
    columns = input_columns(model)
    defaults = defaults or {}
    with st.expander("Score many records from a CSV file"):
        st.caption(f"The file needs these columns: {len(columns)} in total. "
                   + ("Missing sensor columns are filled with typical training values." if defaults else ""))
        st.download_button("Download a CSV template", pd.DataFrame([template]).to_csv(index=False),
                           file_name=f"{name}_template.csv", mime="text/csv", key=f"template_{name}")
        uploaded = st.file_uploader("Upload a CSV file", type="csv", key=f"upload_{name}")
        if uploaded is None:
            return
        data = pd.read_csv(uploaded)
        missing = [c for c in columns if c not in data.columns]
        unfillable = [c for c in missing if c not in defaults]
        if unfillable:
            st.error(f"These columns are missing from the file: {unfillable[:6]}"
                     + (" ..." if len(unfillable) > 6 else ""))
            return
        for column in missing:
            data[column] = defaults[column]
        probability = model.predict_proba(data[columns])[:, 1]
        output = data.copy()
        output.insert(0, "risk_level", [get_risk(p)[0] for p in probability])
        output.insert(0, "probability_%", (probability * 100).round(1))
        output = output.sort_values("probability_%", ascending=False)

        counts = output["risk_level"].value_counts()
        c1, c2, c3 = st.columns(3)
        for column, level in zip((c1, c2, c3), ("High", "Medium", "Low")):
            column.metric(f"{level} risk", int(counts.get(level, 0)))
        st.dataframe(output.head(200))
        st.download_button("Download the scored file", output.to_csv(index=False),
                           file_name=f"{name}_scored.csv", mime="text/csv", key=f"download_{name}")


# ===================== Navigation =====================
def go(page):
    st.session_state["nav"] = page


with st.sidebar:
    logo = base64.b64encode(logo_svg(AMBER).encode()).decode()
    html(f'<div class="side-brand"><img src="data:image/svg+xml;base64,{logo}" alt="logo">'
         f'<div class="side-title">Predictive Maintenance</div></div>'
         '<div class="side-note" style="margin-bottom:16px">Machine learning pipelines built with scikit-learn.</div>')
    st.radio("Go to", list(NAV_LABELS), key="nav", format_func=NAV_LABELS.get, label_visibility="collapsed")
    html('<div class="side-note" style="margin-top:18px"><b>Model colours</b></div>')
    for key in INFO:
        html(f'<div class="side-note"><span class="dot" style="background:{INFO[key]["color"]}"></span>'
             f'{INFO[key]["title"]}</div>')
    html(f'<div class="side-note" style="margin-top:18px"><b>Risk levels</b><br>'
         f'Low below {RISK_LEVELS[1][0] * 100:.0f}%, Medium up to {RISK_LEVELS[0][0] * 100:.0f}%, '
         f'High from {RISK_LEVELS[0][0] * 100:.0f}%. These are business rules, not learned by the model.</div>')


# ===================== Page: Overview =====================
def page_overview():
    strip = "".join(f'<span style="background:{INFO[k]["color"]}"></span>' for k in INFO)
    hero_pics = "".join(picture(INFO[k]["art"], INFO[k]["color"], INFO[k]["title"]) for k in INFO)
    html(f'<div class="hero"><div class="hero-text"><h1>Smart Industrial Predictive Maintenance</h1>'
         f'<p>Four trained models that estimate machine failure risk from sensor data, '
         f'for the automotive and food processing industries.</p></div>'
         f'<div class="hero-pics">{hero_pics}</div></div>'
         f'<div class="strip">{strip}</div>')

    st.subheader("The four models at a glance")
    names = list(INFO)
    for pair in (names[:2], names[2:]):
        columns = st.columns(2)
        for column, name in zip(columns, pair):
            with column:
                html(model_card(name))
    st.caption("Numbers are test-set scores: data the model never saw during training or tuning.")

    st.subheader("How the three yes/no models compare")
    metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC-AUC")]
    models = ["scania", "ai4i", "food"]
    x, width = np.arange(len(metrics)), 0.26
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, name in enumerate(models):
        results = load_results(name)
        if results is None:
            continue
        values = [results.loc[key, "Test"] for key, _ in metrics]
        bars = ax.bar(x + (i - 1) * width, values, width, color=INFO[name]["color"], label=INFO[name]["short"])
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2, color=INK)
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Test score")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.info("**Reading the scores honestly.** SCANIA is real truck data and a hard problem, so its scores are "
            "modest. AI4I is synthetic and the food tunnel data is simulated, so their high scores come from "
            "clean artificial patterns and should not be read as real-factory accuracy.")

    st.subheader("Which industry do you want to explore?")
    left, right = st.columns(2)
    with left:
        html(f"""
        <div class="choose" style="--c:{AMBER}">
          <div class="pics">{picture("truck", AMBER, "Truck")}{picture("machine", STEEL, "Machine")}</div>
          <h3>Automotive</h3>
          <p>Heavy trucks and machining lines.</p>
          <ul><li>Truck component repair risk (SCANIA, real data)</li>
              <li>Machine failure and failure type (AI4I, synthetic data)</li></ul>
        </div>
        """)
        wide(st.button, "Open automotive models", key="open_auto", on_click=go, args=("Automotive",))
    with right:
        html(f"""
        <div class="choose" style="--c:{TEAL}">
          <div class="pics">{picture("tunnel", TEAL, "Cooling tunnel")}{picture("sensor", TEAL, "Sensors")}</div>
          <h3>Food processing</h3>
          <p>Cooling tunnel on a food production line.</p>
          <ul><li>Cooling tunnel failure risk (simulated data)</li>
              <li>Inputs: temperature, belt tension, lubricant viscosity</li></ul>
        </div>
        """)
        wide(st.button, "Open food processing model", key="open_food", on_click=go, args=("Food processing",))


# ===================== Page: Automotive =====================
AI4I_PRESETS = {
    "Custom values": None,
    "Normal machine": ("M", 300.0, 310.0, 1500, 40.0, 50),
    "Overload: low speed, high torque, worn tool": ("L", 302.5, 310.5, 1300, 65.0, 210),
    "Very high speed, very low torque": ("L", 300.0, 310.0, 2800, 5.0, 100),
    "Worn tool": ("L", 300.0, 310.0, 1500, 45.0, 240),
    "Poor heat dissipation": ("H", 302.0, 308.5, 1400, 45.0, 120),
}
AI4I_KEYS = ["ai_type", "ai_air", "ai_process", "ai_rpm", "ai_torque", "ai_wear"]


def apply_ai4i_preset():
    values = AI4I_PRESETS[st.session_state["ai_preset"]]
    if values:
        for key, value in zip(AI4I_KEYS, values):
            st.session_state[key] = value


def tab_ai4i():
    st.markdown("Pick an example or move the sliders. The predictions update instantly.")
    st.selectbox("Start from an example", list(AI4I_PRESETS), key="ai_preset", on_change=apply_ai4i_preset)
    c1, c2 = st.columns(2)
    with c1:
        machine_type = st.selectbox("Product type", ["L", "M", "H"], key="ai_type", index=1,
                                    help="L = low, M = medium, H = high quality variant")
        air_temp = st.slider("Air temperature [K]", 295.0, 305.0, 300.0, 0.1, key="ai_air")
        process_temp = st.slider("Process temperature [K]", 305.0, 314.0, 310.0, 0.1, key="ai_process")
    with c2:
        rpm = st.slider("Rotational speed [rpm]", 1100, 2900, 1500, 10, key="ai_rpm")
        torque = st.slider("Torque [Nm]", 3.0, 77.0, 40.0, 0.5, key="ai_torque")
        tool_wear = st.slider("Tool wear [min]", 0, 255, 100, 1, key="ai_wear")

    machine = {"Type": machine_type, "Air temperature [K]": air_temp, "Process temperature [K]": process_temp,
               "Rotational speed [rpm]": rpm, "Torque [Nm]": torque, "Tool wear [min]": tool_wear}

    st.markdown("#### Will the machine fail?")
    show_binary(predict_binary(get_model("ai4i"), machine), "failure")

    st.markdown("#### Which failure is the most likely?")
    st.caption("This second model was trained only on machines that failed, so read it as "
               "'if a failure happens, this is the likely cause'.")
    show_failure_type(predict_multiclass(get_model("ai4i_failure_type"), machine), INDIGO)

    st.markdown("#### Model quality")
    q1, q2 = st.tabs(["Failure yes or no", "Failure type"])
    with q1:
        model_quality("ai4i", extra_figures=REPORTS_DIR / "figures" / "ai4i")
    with q2:
        model_quality("ai4i_failure_type")
    batch_scoring("ai4i", machine)


def tab_scania():
    profile = scania_profile()
    results = load_results("scania")
    f1 = results.loc["f1", "Test"] if results is not None else float("nan")
    st.info(f"**About this model.** SCANIA is a hard, real-world problem (test F1 about {f1:.2f}). "
            "Each sensor moves the score only a little, so use it to rank trucks by relative risk "
            "rather than as a precise forecast.")

    st.markdown("#### Truck configuration")
    machine = {}
    columns = st.columns(4)
    for i, spec in enumerate(profile["spec_cols"]):
        options = profile["options"][spec]
        default = options.index(profile["common"][spec]) if profile["common"][spec] in options else 0
        with columns[i % 4]:
            machine[spec] = st.selectbox(spec.replace("_", " "), options, index=default, key=f"sc_{spec}")

    st.markdown("#### Most influential sensor readouts")
    columns = st.columns(3)
    for i, sensor in enumerate(profile["top"]):
        median, mean, std = profile["median"][sensor], profile["mean"][sensor], profile["std"][sensor]
        high = float(max(mean + 2 * std, median * 2, 1.0))
        with columns[i % 3]:
            machine[sensor] = st.slider(f"Sensor {sensor}", 0.0, high, float(median),
                                        step=high / 200, format="%.0f", key=f"sc_{sensor}")
    st.caption(f"The other {len(profile['num_cols']) - len(profile['top'])} sensor readouts are set to the "
               "typical (median) value of the training data.")

    for sensor in profile["num_cols"]:
        machine.setdefault(sensor, profile["median"][sensor])

    st.markdown("#### Will Component X need a repair?")
    show_binary(predict_binary(get_model("scania"), machine), "repair")

    st.markdown("#### Model quality")
    model_quality("scania")
    defaults = {**profile["median"], **profile["common"]}
    batch_scoring("scania", {c: machine[c] for c in input_columns(get_model("scania"))}, defaults)


def page_automotive():
    section_band("Automotive", "Heavy trucks and machining lines: estimate failure risk from sensor data.", AMBER,
                 arts=[("truck", AMBER), ("machine", STEEL)])
    truck, machining = st.tabs(["Truck component (SCANIA)", "Machining line (AI4I)"])
    with truck:
        tab_scania()
    with machining:
        tab_ai4i()
    wide(st.button, "Back to overview", key="back_auto", on_click=go, args=("Overview",))


# ===================== Page: Food processing =====================
FOOD_PRESETS = {
    "Custom values": None,
    "Normal conditions": (5.2, 80.0, 42.0),
    "Very cold temperature": (-3.0, 80.0, 42.0),
    "Low lubricant viscosity": (5.0, 80.0, 25.0),
    "Very high belt tension": (5.0, 110.0, 42.0),
}
FOOD_KEYS = ["fd_temp", "fd_belt", "fd_visc"]
FOOD_COLUMNS = ["Temperature (°C)", "Belt Tension (N)", "Lubricant Viscosity (Pa·s)"]


def apply_food_preset():
    values = FOOD_PRESETS[st.session_state["fd_preset"]]
    if values:
        for key, value in zip(FOOD_KEYS, values):
            st.session_state[key] = value


def page_food():
    section_band("Food processing", "Cooling tunnel on a food production line: estimate failure risk "
                 "from three sensors.", TEAL, arts=[("tunnel", TEAL), ("sensor", TEAL)])
    st.info("**About this data.** The food dataset comes from a simulation, not from real factory sensors. "
            "Its near-perfect scores reflect clean artificial patterns and should not be read as real-world accuracy.")
    st.markdown("Pick an example or move the sliders. The prediction updates instantly.")
    st.selectbox("Start from an example", list(FOOD_PRESETS), key="fd_preset", on_change=apply_food_preset)
    c1, c2, c3 = st.columns(3)
    with c1:
        temperature = st.slider("Temperature (°C)", -6.0, 12.0, 5.0, 0.1, key="fd_temp")
    with c2:
        belt = st.slider("Belt tension (N)", 50.0, 115.0, 80.0, 0.5, key="fd_belt")
    with c3:
        viscosity = st.slider("Lubricant viscosity (Pa·s)", 15.0, 75.0, 42.0, 0.5, key="fd_visc")

    machine = dict(zip(FOOD_COLUMNS, (temperature, belt, viscosity)))
    st.markdown("#### Will the cooling tunnel fail?")
    show_binary(predict_binary(get_model("food"), machine), "failure")

    st.markdown("#### Model quality")
    model_quality("food")
    batch_scoring("food", machine)
    wide(st.button, "Back to overview", key="back_food", on_click=go, args=("Overview",))


# ===================== Router =====================
page = st.session_state["nav"]
if page == "Overview":
    page_overview()
elif page == "Automotive":
    page_automotive()
else:
    page_food()