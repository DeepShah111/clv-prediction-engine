"""
Customer Intelligence Platform v3.3.0
======================================
Visual redesign: bright light theme, one colour family per tab, gradient banners,
card-style KPIs, pill tabs and bold buttons. The prediction logic is identical to v3.2.0.

Requires Streamlit >= 1.50 (width="stretch") and the theme file .streamlit/config.toml.
"""

import os, io, sys, warnings, logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import streamlit as st
from pathlib import Path

warnings.filterwarnings("ignore")
logging.getLogger("shap").setLevel(logging.ERROR)
logger = logging.getLogger("clv_app")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
os.environ.setdefault("CLV_BASE_DIR", str(_HERE))

from src.config import MODELS_DIR, GRAPHS_DIR, FEATURE_COLS

# =============================================================================
# Constants
# =============================================================================
SEGMENT_P20  = 150.0
SEGMENT_P80  = 1_200.0
LOG_PRED_MAX = 12.0

# One colour family per tab:  (main colour, light end of the gradient)
THEME = {
    "intel": ("#6C5CE7", "#A29BFE"),   # violet
    "seg":   ("#0F9D9A", "#2BC4B8"),   # teal
    "anom":  ("#F2545B", "#FF8A5B"),   # coral
    "prod":  ("#F97316", "#FBBF24"),   # orange
    "batch": ("#2F80ED", "#56CCF2"),   # blue
}

RISK_COLOURS = {
    "🔴 High":    "#E63946",
    "🟡 Medium":  "#F59E0B",
    "🟢 Low":     "#10B981",
    "⚪ Unknown": "#8892a4",
}
SEG_COLOURS = {
    "High-Value Customers":   "#6C5CE7",
    "Regular Customers":      "#0F9D9A",
    "Mid-Value Customers":    "#2F80ED",
    "Low-Value Customers":    "#F97316",
    # names used by older bundles
    "Champions":              "#0F9D9A",
    "Loyal Customers":        "#6C5CE7",
    "🏆 Champions":           "#F59E0B",
    "🐋 Dormant Whales":      "#6C5CE7",
    "📈 Growing Mid-Tier":    "#0F9D9A",
    "🔁 High-Freq Low-Value": "#F97316",
    "💤 Lost Customers":      "#E63946",
    "🐋 Loyal Customers":     "#6C5CE7",
    "👥 Champions":           "#0F9D9A",
}

# Typical values used for any feature that is not supplied (batch uploads).
FEATURE_DEFAULTS = {
    "Recency": 365.0, "Frequency": 4.0, "Monetary": 300.0,
    "Prob_Pred_Txn": 1.5, "Prob_Pred_Val": 280.0, "Prob_Alive": 0.65,
    "Interpurchase_Std": 45.0, "Purchase_Rate": 0.012,
    "Days_Since_Purchase": 60.0, "Revenue_Per_Day": 1.8,
    "Unique_Products": 12.0, "Visit_Diversity": 5.0,
    "Avg_Basket_Size": 3.2, "Return_Rate": 0.04,
    "Monetary_Percentile": 0.50, "Max_Single_Order": 250.0,
}

# =============================================================================
# Page config + CSS (light theme, colourful sections)
# =============================================================================
st.set_page_config(
    page_title="Customer Intelligence Platform",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    :root {
        --ink: #1F2A44;
        --muted: #6B7690;
        --line: #E4E8F2;
        --card: #FFFFFF;
    }

    /* ── Page ── */
    .stApp { background: linear-gradient(180deg, #F6F7FB 0%, #EDF0FA 100%); color: var(--ink); }
    .block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1280px; }
    h1, h2, h3, h4, h5 { color: var(--ink); }

    /* ── Title ── */
    .app-title {
        font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em; margin: 0; line-height: 1.15;
        background: linear-gradient(90deg, #6C5CE7 0%, #0F9D9A 38%, #F2545B 72%, #F97316 100%);
        -webkit-background-clip: text; background-clip: text; color: transparent;
    }
    .app-sub { color: var(--muted); margin: 4px 0 10px 0; font-size: 1rem; }
    .chip {
        display: inline-block; padding: 4px 12px; border-radius: 999px; margin: 0 6px 6px 0;
        font-size: 0.78rem; font-weight: 700; color: #fff;
    }

    /* ── Tab banners & section titles ── */
    .banner {
        border-radius: 18px; padding: 20px 26px; margin: 8px 0 18px 0; color: #fff;
        box-shadow: 0 10px 24px rgba(31, 42, 68, 0.14);
    }
    .banner-title { font-size: 1.5rem; font-weight: 800; color: #fff; line-height: 1.2; }
    .banner-sub   { font-size: 0.95rem; color: rgba(255,255,255,0.93); margin-top: 4px; }
    .sec { display: flex; align-items: center; gap: 10px; margin: 24px 0 10px 0;
           font-weight: 800; font-size: 1.08rem; color: var(--ink); }
    .sec .bar { width: 6px; height: 22px; border-radius: 4px; display: inline-block; }

    /* ── KPI cards ── */
    .kpi-card {
        background: var(--card); border-radius: 14px; padding: 16px 18px; margin-bottom: 10px;
        border: 1px solid var(--line); border-top: 4px solid #6C5CE7;
        box-shadow: 0 4px 14px rgba(31, 42, 68, 0.07);
    }
    .kpi-card .label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
                       color: var(--muted); font-weight: 700; margin-bottom: 4px; }
    .kpi-card .value { font-size: 1.75rem; font-weight: 800; color: var(--ink); line-height: 1.15; }
    .kpi-card .sub   { font-size: 0.78rem; color: var(--muted); margin-top: 3px; }

    /* ── Result cards ── */
    .result-card {
        border-radius: 16px; padding: 18px 20px; height: 100%;
        border: 1px solid var(--line); box-shadow: 0 6px 18px rgba(31, 42, 68, 0.09);
    }
    .result-card .card-title { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.1em;
                               color: var(--muted); font-weight: 700; margin-bottom: 8px; }
    .result-card .card-value { font-size: 1.75rem; font-weight: 800; line-height: 1.2; }
    .result-card .card-sub   { font-size: 0.8rem; color: var(--muted); margin-top: 6px; }

    /* ── Flag pills ── */
    .flag-pill { display: inline-block; padding: 5px 13px; border-radius: 999px;
                 font-size: 0.78rem; font-weight: 700; margin: 3px; }
    .flags-label { color: var(--muted); font-size: 0.75rem; text-transform: uppercase;
                   letter-spacing: 0.08em; font-weight: 700; }

    /* ── Recommendation cards ── */
    .rec-item {
        background: var(--card); border-radius: 12px; padding: 12px 16px; margin: 8px 0;
        border: 1px solid var(--line); border-left: 6px solid #F97316;
        box-shadow: 0 3px 10px rgba(31, 42, 68, 0.06);
    }
    .rec-item .rec-name  { color: var(--ink); font-weight: 800; font-size: 0.95rem; }
    .rec-item .rec-stats { color: var(--muted); font-size: 0.8rem; margin-top: 3px; }

    .section-divider { border: none; border-top: 1px solid var(--line); margin: 22px 0; }

    /* ── Tabs: coloured pills ── */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 0; background: transparent; padding-bottom: 6px; }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px; height: auto; border-radius: 999px; background: #FFFFFF;
        border: 1px solid var(--line); color: var(--ink); font-weight: 700;
        box-shadow: 0 2px 6px rgba(31, 42, 68, 0.05);
    }
    .stTabs [data-baseweb="tab"] p { color: inherit; margin: 0; font-size: 0.92rem; font-weight: 700; }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
    .stTabs [data-baseweb="tab-list"] button:nth-of-type(1)[aria-selected="true"] {
        background: linear-gradient(135deg, #6C5CE7, #A29BFE); color: #fff; border-color: transparent;
        box-shadow: 0 6px 14px rgba(108, 92, 231, 0.40); }
    .stTabs [data-baseweb="tab-list"] button:nth-of-type(2)[aria-selected="true"] {
        background: linear-gradient(135deg, #0F9D9A, #2BC4B8); color: #fff; border-color: transparent;
        box-shadow: 0 6px 14px rgba(15, 157, 154, 0.40); }
    .stTabs [data-baseweb="tab-list"] button:nth-of-type(3)[aria-selected="true"] {
        background: linear-gradient(135deg, #F2545B, #FF8A5B); color: #fff; border-color: transparent;
        box-shadow: 0 6px 14px rgba(242, 84, 91, 0.40); }
    .stTabs [data-baseweb="tab-list"] button:nth-of-type(4)[aria-selected="true"] {
        background: linear-gradient(135deg, #F97316, #FBBF24); color: #fff; border-color: transparent;
        box-shadow: 0 6px 14px rgba(249, 115, 22, 0.40); }
    .stTabs [data-baseweb="tab-list"] button:nth-of-type(5)[aria-selected="true"] {
        background: linear-gradient(135deg, #2F80ED, #56CCF2); color: #fff; border-color: transparent;
        box-shadow: 0 6px 14px rgba(47, 128, 237, 0.40); }

    /* ── Buttons ── */
    button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
        border-radius: 12px; border: 2px solid #6C5CE7; color: #6C5CE7; font-weight: 700; background: #FFFFFF;
    }
    button[kind="primary"], [data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #6C5CE7 0%, #8E7CFF 100%); color: #FFFFFF; border: 0;
        border-radius: 14px; padding: 0.8rem 1.4rem; font-weight: 800; font-size: 1.02rem;
        box-shadow: 0 8px 18px rgba(108, 92, 231, 0.38); transition: transform .15s ease, box-shadow .15s ease;
    }
    button[kind="primary"] p, [data-testid="stBaseButton-primary"] p { color: #FFFFFF; font-weight: 800; }
    button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
        transform: translateY(-2px); filter: brightness(1.07); box-shadow: 0 12px 24px rgba(108, 92, 231, 0.45); color: #fff;
    }
    /* per-tab button colours */
    [id$="-tabpanel-1"] button[kind="primary"], [id$="-tabpanel-1"] [data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #0F9D9A, #2BC4B8); box-shadow: 0 8px 18px rgba(15, 157, 154, 0.38); }
    [id$="-tabpanel-2"] button[kind="primary"], [id$="-tabpanel-2"] [data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #F2545B, #FF8A5B); box-shadow: 0 8px 18px rgba(242, 84, 91, 0.38); }
    [id$="-tabpanel-2"] button[kind="secondary"], [id$="-tabpanel-2"] [data-testid="stBaseButton-secondary"] {
        border-color: #F2545B; color: #F2545B; }
    [id$="-tabpanel-3"] button[kind="primary"], [id$="-tabpanel-3"] [data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #F97316, #FBBF24); box-shadow: 0 8px 18px rgba(249, 115, 22, 0.38); }
    [id$="-tabpanel-3"] button[kind="secondary"], [id$="-tabpanel-3"] [data-testid="stBaseButton-secondary"] {
        border-color: #F97316; color: #F97316; }
    [id$="-tabpanel-4"] button[kind="primary"], [id$="-tabpanel-4"] [data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #2F80ED, #56CCF2); box-shadow: 0 8px 18px rgba(47, 128, 237, 0.38); }

    /* ── Images, tables, boxes ── */
    [data-testid="stImage"] img { border-radius: 12px; border: 1px solid var(--line);
                                  box-shadow: 0 4px 14px rgba(31, 42, 68, 0.09); }
    [data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid var(--line); }
    [data-testid="stExpander"] { background: #FFFFFF; border: 1px solid var(--line); border-radius: 12px; }
    [data-testid="stMetric"] { background: #FFFFFF; border: 1px solid var(--line); border-radius: 12px; padding: 12px 16px; }
    [data-testid="stFileUploader"] section { border: 2px dashed #2F80ED; border-radius: 14px; background: #F2F8FF; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #FFFFFF 0%, #EEF1FF 100%); border-right: 1px solid var(--line); }
    .side-title { font-size: 1.3rem; font-weight: 800; color: var(--ink); line-height: 1.2; }
    .side-ver   { display: inline-block; margin-top: 6px; padding: 3px 10px; border-radius: 999px;
                  background: linear-gradient(135deg, #6C5CE7, #A29BFE); color: #fff; font-size: 0.74rem; font-weight: 700; }
    .side-head  { margin: 18px 0 6px 0; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.1em;
                  font-weight: 800; color: var(--muted); }
    .side-chip  { padding: 7px 10px; border-radius: 10px; margin: 5px 0; font-size: 0.82rem; font-weight: 700;
                  background: #FFFFFF; border: 1px solid var(--line); }
    .side-chip.ok   { border-left: 5px solid #10B981; color: #065F46; }
    .side-chip.wait { border-left: 5px solid #9CA3AF; color: #6B7280; }
    .tier { display: inline-block; padding: 4px 11px; border-radius: 999px; margin: 3px 4px 3px 0;
            font-size: 0.76rem; font-weight: 800; color: #fff; }
    .side-foot { margin-top: 18px; color: #8A93A8; font-size: 0.75rem; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Cached Loaders
# =============================================================================

@st.cache_resource(show_spinner="Loading models…")
def load_clv_bundle():
    p = MODELS_DIR / "clv_champion_bundle.pkl"
    if not p.exists():
        st.error(f"❌ CLV bundle not found: `{p}`")
        st.stop()
    return joblib.load(p)

@st.cache_resource(show_spinner=False)
def load_seg_bundle():
    p = MODELS_DIR / "segmentation_bundle.pkl"
    return joblib.load(p) if p.exists() else None

@st.cache_resource(show_spinner=False)
def load_richer_seg_bundle():
    p = MODELS_DIR / "richer_seg_bundle.pkl"
    return joblib.load(p) if p.exists() else None

@st.cache_resource(show_spinner=False)
def load_anomaly_bundle():
    p = MODELS_DIR / "anomaly_bundle.pkl"
    return joblib.load(p) if p.exists() else None

@st.cache_resource(show_spinner=False)
def load_ar_bundle():
    p = MODELS_DIR / "association_rules_bundle.pkl"
    return joblib.load(p) if p.exists() else None

@st.cache_data(show_spinner=False)
def load_csv(filename):
    p = GRAPHS_DIR / filename
    return pd.read_csv(p) if p.exists() else None

def _img(name):
    p = GRAPHS_DIR / name
    return p if p.exists() else None


# =============================================================================
# Helpers
# =============================================================================

def _build_row(overrides):
    return pd.DataFrame([{**FEATURE_DEFAULTS, **overrides}])[FEATURE_COLS]

def _predict_clv(model, row):
    log_pred = float(np.clip(model.predict(row), 0, LOG_PRED_MAX)[0])
    dollar   = float(np.expm1(log_pred))
    # NOTE: the range is an indicative +-15% band, not a statistical confidence interval.
    return {"log": log_pred, "dollar": dollar,
            "low": max(0.0, dollar * 0.85), "high": dollar * 1.15}

def _clv_tier(dollar):
    if dollar < 0.01:          return "💤 Churned",  "#E63946"
    elif dollar < SEGMENT_P20: return "📉 Low",       "#F97316"
    elif dollar < SEGMENT_P80: return "💰 Mid",       "#2F80ED"
    else:                      return "🐋 Whale",     "#6C5CE7"

def _assign_cluster(row_df, bundle):
    """Segment of ONE customer (row_df has one row). Returns (cluster_id, name)."""
    if bundle is None:
        return None, "Unknown"
    try:
        cols   = bundle["cols_used"]
        scaler = bundle["scaler"]
        pca    = bundle.get("pca")
        kmeans = bundle["kmeans"]
        labels = bundle.get("segment_labels", {})
        avail  = [c for c in cols if c in row_df.columns]
        Xs     = scaler.transform(row_df[avail].fillna(0))
        if pca is not None:
            Xs = pca.transform(Xs)
        cid = int(kmeans.predict(Xs)[0])
        return cid, labels.get(cid, f"Cluster {cid}")
    except Exception:
        logger.exception("Segment assignment failed")
        return None, "Unknown"

def _assign_clusters_batch(df, bundle):
    """Segment names for MANY customers at once (vectorised)."""
    if bundle is None:
        return ["Unknown"] * len(df)
    try:
        cols   = bundle["cols_used"]
        scaler = bundle["scaler"]
        pca    = bundle.get("pca")
        kmeans = bundle["kmeans"]
        labels = bundle.get("segment_labels", {})
        avail  = [c for c in cols if c in df.columns]
        Xs     = scaler.transform(df[avail].fillna(0))
        if pca is not None:
            Xs = pca.transform(Xs)
        ids = kmeans.predict(Xs)
        return [labels.get(int(i), f"Cluster {int(i)}") for i in ids]
    except Exception:
        logger.exception("Batch segment assignment failed")
        return ["Unknown"] * len(df)

def _normalise_if_score(raw, bundle):
    """
    Scales raw Isolation Forest scores (higher = more anomalous) to [0, 1] with the
    SAME min/max used at training time (bundle["norm"]). Bundles trained before that
    fix have no saved values and use a legacy approximation (raw / 0.5).
    Works on a single number or on an array.
    """
    norm = bundle.get("norm") or {}
    lo, hi = norm.get("if_min"), norm.get("if_max")
    if lo is not None and hi is not None and hi > lo:
        return np.clip((raw - lo) / (hi - lo), 0.0, 1.0)
    return np.clip(raw / 0.5, 0.0, 1.0)

def _risk_label(score, short=False):
    if score >= 0.65:
        return "🔴 High"
    if score >= 0.40:
        return "🟡 Med" if short else "🟡 Medium"
    return "🟢 Low"

def _score_anomaly(bundle, feature_dict):
    """Isolation-Forest-only risk indicator for ONE customer."""
    if bundle is None:
        return {"score": 0.0, "risk": "⚪ Unknown", "is_anomaly": False,
                "is_high_return": False, "error": True}
    try:
        cols     = bundle["cols_used"]
        scaler   = bundle["scaler"]
        if_model = bundle["isolation_forest"]
        thresh   = bundle.get("thresholds", {})
        row      = pd.DataFrame([{c: feature_dict.get(c, FEATURE_DEFAULTS.get(c, 0)) for c in cols}])
        X        = scaler.transform(row.fillna(0))
        raw      = float(-if_model.decision_function(X)[0])
        score    = float(_normalise_if_score(raw, bundle))
        return {
            "score":          round(score, 4),
            "risk":           _risk_label(score),
            "is_anomaly":     score >= thresh.get("anomaly_score", 0.50),
            "is_high_return": bool(feature_dict.get("Return_Rate", 0) > thresh.get("return_rate", 0.30)
                                   and score > thresh.get("high_return_min", 0.40)),
            "error":          False,
        }
    except Exception:
        logger.exception("Anomaly scoring failed")
        return {"score": 0.0, "risk": "⚪ Unknown", "is_anomaly": False,
                "is_high_return": False, "error": True}

def _score_anomaly_batch(bundle, df):
    """Isolation-Forest-only scores for MANY customers (vectorised)."""
    try:
        cols = bundle["cols_used"]
        X = df.reindex(columns=cols)
        for c in cols:
            X[c] = X[c].fillna(FEATURE_DEFAULTS.get(c, 0))
        raw = -bundle["isolation_forest"].decision_function(bundle["scaler"].transform(X))
        return np.asarray(_normalise_if_score(raw, bundle), dtype=float)
    except Exception:
        logger.exception("Batch anomaly scoring failed")
        return np.full(len(df), np.nan)

def _get_recommendations(ar_bundle, product_query, top_n=5):
    if ar_bundle is None or not product_query:
        return []
    lookup  = ar_bundle.get("lookup", {})
    q       = product_query.upper()
    if q in lookup:
        return lookup[q][:top_n]
    matches = [k for k in lookup
               if isinstance(k, str) and not k.startswith("frozenset") and q in k]
    return lookup[matches[0]][:top_n] if matches else []

def _batch_predict(model, df):
    df = df.copy()                                   # never modify the caller's table
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = FEATURE_DEFAULTS.get(col, 0.0)
    X     = df[FEATURE_COLS].fillna({c: FEATURE_DEFAULTS.get(c, 0) for c in FEATURE_COLS})
    preds = np.expm1(np.clip(model.predict(X), 0, LOG_PRED_MAX))
    out   = df.copy()
    out["CLV_Predicted_90d"] = np.round(preds, 2)
    out["CLV_Low"]           = np.round(np.maximum(0, preds * 0.85), 2)
    out["CLV_High"]          = np.round(preds * 1.15, 2)
    out["Segment"]           = [_clv_tier(d)[0] for d in preds]
    return out, preds

def _shap_fig(model, row):
    if not SHAP_AVAILABLE:
        return None
    est = getattr(model, "regressor_", model)
    if not hasattr(est, "feature_importances_"):
        return None
    try:
        exp = shap.TreeExplainer(est)(row)
        fig, ax = plt.subplots(figsize=(10, 5))
        plt.sca(ax)
        shap.plots.waterfall(exp[0], max_display=12, show=False)
        plt.tight_layout()
        return fig
    except Exception as e:
        logger.exception("SHAP chart failed")
        st.caption(f"SHAP chart unavailable ({type(e).__name__}).")
        return None


# ── presentation helpers ─────────────────────────────────────────────────────

def _banner(title, subtitle, key):
    c1, c2 = THEME[key]
    st.markdown(
        f'<div class="banner" style="background:linear-gradient(120deg,{c1} 0%,{c2} 100%)">'
        f'<div class="banner-title">{title}</div>'
        f'<div class="banner-sub">{subtitle}</div></div>',
        unsafe_allow_html=True,
    )

def _section(title, key_or_colour):
    colour = THEME[key_or_colour][0] if key_or_colour in THEME else key_or_colour
    st.markdown(
        f'<div class="sec"><span class="bar" style="background:{colour}"></span>{title}</div>',
        unsafe_allow_html=True,
    )

def _kpi(label, value, sub="", accent="#6C5CE7"):
    st.markdown(
        f'<div class="kpi-card" style="border-top-color:{accent}">'
        f'<div class="label">{label}</div>'
        f'<div class="value" style="color:{accent}">{value}</div>'
        f'{"<div class=sub>" + sub + "</div>" if sub else ""}'
        f'</div>',
        unsafe_allow_html=True,
    )

def _result_card(title, value, sub="", accent="#6C5CE7"):
    st.markdown(
        f'<div class="result-card" style="background:linear-gradient(135deg,{accent}22 0%,#FFFFFF 70%);'
        f'border-left:6px solid {accent}">'
        f'<div class="card-title">{title}</div>'
        f'<div class="card-value" style="color:{accent}">{value}</div>'
        f'{"<div class=card-sub>" + sub + "</div>" if sub else ""}'
        f'</div>',
        unsafe_allow_html=True,
    )

# =============================================================================
# Load bundles
# =============================================================================
clv_bundle     = load_clv_bundle()
seg_bundle     = load_seg_bundle()
rs_bundle      = load_richer_seg_bundle()
anomaly_bundle = load_anomaly_bundle()
ar_bundle      = load_ar_bundle()
model          = clv_bundle["model"]

# =============================================================================
# Sidebar
# =============================================================================
with st.sidebar:
    st.markdown(
        '<div class="side-title">Customer<br>Intelligence</div>'
        '<span class="side-ver">Platform v3.3.0</span>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-head">Models</div>', unsafe_allow_html=True)
    bundles = [
        ("CLV Predictor",         clv_bundle),
        ("K-Means Segmentation",  seg_bundle),
        ("Richer Seg (k=2..5)",   rs_bundle),
        ("Anomaly Detection",     anomaly_bundle),
        ("Association Rules",     ar_bundle),
    ]
    for name, b in bundles:
        css  = "ok" if b else "wait"
        icon = "✅" if b else "⏳"
        st.markdown(f'<div class="side-chip {css}">{icon} {name}</div>', unsafe_allow_html=True)

    st.markdown('<div class="side-head">CLV Tiers</div>', unsafe_allow_html=True)
    st.markdown(
        '<span class="tier" style="background:#6C5CE7">🐋 Whale</span>'
        '<span class="tier" style="background:#2F80ED">💰 Mid</span>'
        '<span class="tier" style="background:#F97316">📉 Low</span>'
        '<span class="tier" style="background:#E63946">💤 Churned</span>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="side-foot">Whale ≥ &#36;{SEGMENT_P80:,.0f} · Mid ≥ &#36;{SEGMENT_P20:,.0f} · Low > &#36;0 · Churned = &#36;0</div>',
        unsafe_allow_html=True,
    )

    v = clv_bundle.get("version", "?")
    t = str(clv_bundle.get("timestamp", "unknown"))
    st.markdown(
        f'<div class="side-foot">Model v{v} · {t[:10] if t != "unknown" else "?"}</div>',
        unsafe_allow_html=True,
    )

# =============================================================================
# Page header
# =============================================================================
st.markdown(
    '<div class="app-title">🛍️ Customer Intelligence Platform</div>'
    '<div class="app-sub">One platform for customer value, behaviour, risk and products</div>'
    '<div>'
    '<span class="chip" style="background:#6C5CE7">CLV prediction</span>'
    '<span class="chip" style="background:#0F9D9A">Behavioural segmentation</span>'
    '<span class="chip" style="background:#F2545B">Anomaly detection</span>'
    '<span class="chip" style="background:#F97316">Product recommendations</span>'
    '<span class="chip" style="background:#2F80ED">Batch scoring</span>'
    '</div>',
    unsafe_allow_html=True,
)

# =============================================================================
# Tabs
# =============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔮 Intelligence",
    "📊 Segments",
    "🚨 Anomaly",
    "🛒 Products",
    "📂 Batch",
])


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — UNIFIED CUSTOMER INTELLIGENCE
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    _banner("🔮 Customer Intelligence",
            "Enter a customer profile and get the predicted 90-day value, segment and anomaly risk in one click.",
            "intel")

    _section("Customer profile", "intel")
    st.caption(
        "Enter the customer's features by hand — all 16 are inputs (none are derived from the others), "
        "so use a realistic combination. One click runs the CLV model, the segment model and the "
        "anomaly model; SHAP explains the CLV."
    )

    # ── Primary inputs (always visible) ──────────────────────────────────────
    p1, p2, p3 = st.columns(3)
    with p1:
        recency   = st.slider("Recency (days between first and last purchase)", 1, 730, 180, 10)
        frequency = st.slider("Frequency (repeat-purchase days)", 1, 100, 8, 1)
    with p2:
        monetary    = st.slider("Monetary — avg order value ($)", 10.0, 5000.0, 450.0, 10.0)
        days_since  = st.slider("Days since last purchase", 1, 365, 45, 1)
    with p3:
        max_order   = st.slider("Max single order ($)", 10.0, 5000.0, 380.0, 10.0)
        return_rate = st.slider("Return rate", 0.0, 1.0, 0.04, 0.01)

    # ── Advanced inputs (collapsed) ───────────────────────────────────────────
    with st.expander("⚙️ Advanced inputs", expanded=False):
        a1, a2, a3 = st.columns(3)
        with a1:
            avg_basket   = st.slider("Avg basket size", 1.0, 50.0, 4.0, 0.5)
            unique_prods = st.slider("Unique products", 1, 200, 15, 1)
            purchase_rate = st.slider("Purchase rate", 0.0, 0.5, 0.018, 0.001)
        with a2:
            revenue_day  = st.slider("Revenue / day ($)", 0.0, 50.0, 2.5, 0.1)
            mon_pct      = st.slider("Monetary percentile", 0.0, 1.0, 0.65, 0.01)
            ipu_std      = st.slider("Interpurchase std", 0.0, 200.0, 30.0, 1.0)
        with a3:
            prob_alive   = st.slider("Prob alive", 0.0, 1.0, 0.72, 0.01)
            prob_txn     = st.slider("Prob pred txn", 0.0, 20.0, 2.1, 0.1)
            prob_val     = st.slider("Prob pred val ($)", 0.0, 5000.0, 420.0, 10.0)
            visit_div    = st.slider("Visit diversity", 1.0, 50.0, 6.0, 0.5)

    analyze_btn = st.button(
        "🚀 Run Intelligence Analysis",
        type="primary", width="stretch"
    )

    # Keep the inputs of the last click, so the report does not vanish when a slider moves
    if analyze_btn:
        st.session_state["report_inputs"] = {
            "Recency": float(recency), "Frequency": float(frequency),
            "Monetary": float(monetary), "Return_Rate": float(return_rate),
            "Days_Since_Purchase": float(days_since), "Max_Single_Order": float(max_order),
            "Avg_Basket_Size": float(avg_basket), "Unique_Products": float(unique_prods),
            "Purchase_Rate": float(purchase_rate), "Revenue_Per_Day": float(revenue_day),
            "Monetary_Percentile": float(mon_pct), "Interpurchase_Std": float(ipu_std),
            "Prob_Alive": float(prob_alive), "Prob_Pred_Txn": float(prob_txn),
            "Prob_Pred_Val": float(prob_val), "Visit_Diversity": float(visit_div),
        }

    overrides = st.session_state.get("report_inputs")

    if overrides:
        row = _build_row(overrides)

        # ── Run all models ────────────────────────────────────────────────────
        clv_result            = _predict_clv(model, row)
        tier, tcolor          = _clv_tier(clv_result["dollar"])
        cluster_id, seg_name  = _assign_cluster(row, seg_bundle)
        anomaly_result        = _score_anomaly(anomaly_bundle, overrides)

        _section("Intelligence report", "intel")
        st.caption("Shows the inputs of your last click on “Run Intelligence Analysis”. Click it again after changing sliders.")

        # ── 4 result cards ────────────────────────────────────────────────────
        rc1, rc2, rc3, rc4 = st.columns(4)
        with rc1:
            _result_card(
                "Predicted 90-Day CLV",
                f"${clv_result['dollar']:,.2f}",
                f"Indicative range (±15%): ${clv_result['low']:,.0f} – ${clv_result['high']:,.0f}",
                accent="#6C5CE7",
            )
        with rc2:
            _result_card(
                "CLV Tier",
                tier,
                f"Threshold: ${SEGMENT_P20:,.0f} / ${SEGMENT_P80:,.0f}",
                accent=tcolor,
            )
        with rc3:
            seg_color = SEG_COLOURS.get(seg_name, "#0F9D9A")
            _result_card(
                "Behavioural Segment",
                seg_name if seg_name != "Unknown" else "—",
                f"K-Means · k={seg_bundle.get('optimal_k','?') if seg_bundle else '?'}",
                accent=seg_color,
            )
        with rc4:
            risk_color = RISK_COLOURS.get(anomaly_result["risk"], "#10B981")
            score_text = ("Score unavailable (see server log)" if anomaly_result.get("error")
                          else f"Score: {anomaly_result['score']:.3f}  [0 = normal, 1 = extreme]")
            _result_card(
                "Anomaly Risk",
                anomaly_result["risk"],
                score_text,
                accent=risk_color,
            )

        # ── Business flags ────────────────────────────────────────────────────
        flags = {
            "🐋 Whale":          (clv_result["dollar"] >= SEGMENT_P80,  "#6C5CE7"),
            "⚠️ Anomalous":      (anomaly_result.get("is_anomaly", False), "#F2545B"),
            "🔁 High Return":    (anomaly_result.get("is_high_return", False), "#F97316"),
            "💤 Churn Risk":     (clv_result["dollar"] < 10,             "#E11D48"),
            "📈 Growth Signal":  (overrides["Frequency"] >= 5 and overrides["Monetary"] >= 200, "#0F9D9A"),
        }
        pills = "".join([
            f'<span class="flag-pill" style="background:{c};color:#fff;box-shadow:0 3px 8px {c}55">{k}</span>'
            if v else
            f'<span class="flag-pill" style="background:#ECEFF6;color:#9AA3B5">{k}</span>'
            for k, (v, c) in flags.items()
        ])
        st.markdown(
            f'<div style="margin:14px 0 6px 0"><div class="flags-label">Business flags</div>'
            f'<div style="margin-top:6px">{pills}</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # ── SHAP + Feature profile ────────────────────────────────────────────
        shap_col, feat_col = st.columns([3, 2])
        with shap_col:
            _section("Why this CLV? — SHAP", "intel")
            st.caption(
                "Explains the spend amount if the customer spends. The final CLV also takes into "
                "account the probability that the customer spends at all."
            )
            if SHAP_AVAILABLE:
                fig = _shap_fig(model, row)
                if fig:
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    st.info("SHAP waterfall unavailable for this model type.")
            else:
                st.warning("Install `shap` to enable feature explanations.")

        with feat_col:
            _section("Feature profile", "intel")
            feat_df = row.T.rename(columns={0: "Value"}).round(4)
            feat_df["Type"] = feat_df.index.map(lambda x:
                "RFM" if x in ["Recency", "Frequency", "Monetary"]
                else ("Behavioural" if x in ["Return_Rate", "Avg_Basket_Size", "Unique_Products"]
                else "Derived"))
            st.dataframe(feat_df, width="stretch", height=400)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — SEGMENTATION LAB
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    _banner("📊 Segmentation Lab",
            "How the number of customer segments was chosen, and what each segment means.",
            "seg")

    # ── k-selection table ─────────────────────────────────────────────────────
    rs_metrics_df = load_csv("richer_seg_metrics.csv")
    cols_show = ["k", "silhouette", "davies_bouldin", "calinski_harabasz", "composite_score"]
    if rs_metrics_df is not None and set(cols_show).issubset(rs_metrics_df.columns):
        _section("K-selection results", "seg")

        def _hl(row):
            is_best = row["composite_score"] == rs_metrics_df["composite_score"].max()
            return ["background-color:#0F9D9A22;font-weight:700" if is_best else "" for _ in row]

        styled = (rs_metrics_df[cols_show].style
                  .apply(_hl, axis=1)
                  .format({"silhouette": "{:.4f}", "davies_bouldin": "{:.4f}",
                           "calinski_harabasz": "{:.0f}", "composite_score": "{:.4f}"}))
        st.dataframe(styled, width="stretch")

        _sorted  = rs_metrics_df.sort_values("k")
        best_k   = int(rs_metrics_df.loc[rs_metrics_df["composite_score"].idxmax(), "k"])
        st.info(
            f"k={best_k} has the highest composite score "
            f"(50% silhouette, 25% Davies-Bouldin, 25% Calinski-Harabasz, each rescaled across the k values tested). "
            f"Silhouette goes from {_sorted['silhouette'].iloc[0]:.2f} at k={int(_sorted['k'].iloc[0])} "
            f"to {_sorted['silhouette'].iloc[-1]:.2f} at k={int(_sorted['k'].iloc[-1])}."
        )

    k_plot = _img("rs_k_comparison.png")
    if k_plot:
        st.image(str(k_plot), caption="Metrics across k — dashed line marks the selected k",
                 width="stretch")

    _section("Cluster visualisations", "seg")

    c1, c2 = st.columns(2)
    with c1:
        p = _img("seg_umap.png") or _img("rs_umap_5seg.png")
        if p: st.image(str(p), caption="UMAP — Cluster Map", width="stretch")
    with c2:
        p = _img("seg_clv_heatmap.png")
        if p: st.image(str(p), caption="Segment × CLV Tier Heatmap", width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        p = _img("rs_segment_profiles.png") or _img("seg_cluster_profiles.png")
        if p: st.image(str(p), caption="Feature Profiles per Segment", width="stretch")
    with c4:
        p = _img("rs_clv_by_segment.png")
        if p: st.image(str(p), caption="CLV Distribution per Segment", width="stretch")

    _section("Segment business summary", "seg")
    cust_df = load_csv("customer_segments.csv")
    if cust_df is not None and "Segment_Name" in cust_df.columns:
        clv_col = next((c for c in ["CLV_Predicted_90d", "Predicted_CLV"]
                        if c in cust_df.columns), None)
        if clv_col:
            summary = (cust_df.groupby("Segment_Name")[clv_col]
                       .agg(N="count", Avg_CLV="mean", Total_CLV="sum")
                       .reset_index())
            summary["Revenue_%"] = (summary["Total_CLV"] / summary["Total_CLV"].sum() * 100).round(1)
            st.caption("Share of the PREDICTED 90-day CLV of the test customers.")
            st.dataframe(summary.round(2), width="stretch")
        else:
            st.info("customer_segments.csv has no predicted-CLV column.")

    with st.expander("More visualisations", expanded=False):
        for fname, cap in [
            ("rs_revenue_treemap.png",  "Revenue Share Treemap"),
            ("seg_tsne.png",            "t-SNE Cluster Map"),
            ("seg_rfm_3d.png",          "3D RFM Scatter"),
            ("seg_dendrogram.png",      "Hierarchical Dendrogram"),
            ("seg_pca_variance.png",    "PCA Scree Plot"),
            ("seg_dbscan_map.png",      "DBSCAN Noise Map"),
            ("seg_elbow_silhouette.png","Elbow + Silhouette"),
        ]:
            p = _img(fname)
            if p: st.image(str(p), caption=cap, width="stretch")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — ANOMALY DETECTION
# ═════════════════════════════════════════════════════════════════════════════
with tab3:
    _banner("🚨 Anomaly Detection",
            "Customers whose behaviour looks unusual, found with an Isolation Forest and an autoencoder.",
            "anom")

    if anomaly_bundle is None:
        st.warning("⏳ Run `run_anomaly_pipeline()` in segmentation.ipynb first.")
    else:
        m = anomaly_bundle.get("metrics", {})
        k1, k2, k3, k4 = st.columns(4)
        with k1: _kpi("Total Customers",   f"{m.get('n_total',0):,}", accent="#6C5CE7")
        with k2: _kpi("Anomalies Flagged", f"{m.get('n_anomaly',0):,}",
                       f"{m.get('pct_anomaly',0):.1f}% of customers", "#F2545B")
        with k3: _kpi("High-Return Flags", f"{m.get('n_high_return',0):,}", accent="#F97316")
        with k4: _kpi("Whale Anomalies",   f"{m.get('n_whale_anomaly',0):,}", accent="#0F9D9A")

        _section("Score distributions", "anom")
        r1, r2 = st.columns(2)
        with r1:
            p = _img("anomaly_score_distribution.png")
            if p: st.image(str(p), caption="Score Distribution + Threshold", width="stretch")
        with r2:
            p = _img("anomaly_feature_importance.png")
            if p: st.image(str(p), caption="Feature Importance", width="stretch")

        r3, r4 = st.columns(2)
        with r3:
            p = _img("anomaly_umap.png")
            if p: st.image(str(p), caption="UMAP — Anomaly Map", width="stretch")
        with r4:
            p = _img("anomaly_return_flags.png")
            if p: st.image(str(p), caption="Return Rate vs Anomaly Score", width="stretch")

        _section("Top flagged customers", "anom")
        st.caption("Offline scores from the training run (Isolation Forest + autoencoder ensemble when available).")
        adf = load_csv("anomaly_scores.csv")
        if adf is not None:
            show_cols = [c for c in ["CustomerID", "Anomaly_Score", "IF_Score", "AE_Score",
                                     "is_anomaly", "is_high_return", "is_suspicious",
                                     "Recency", "Frequency", "Monetary", "Return_Rate"]
                         if c in adf.columns]
            top50 = adf.nlargest(50, "Anomaly_Score")[show_cols]
            def _cs(v):
                if isinstance(v, (int, float)):
                    if v >= 0.65: return "background-color:#F2545B33"
                    if v >= 0.50: return "background-color:#F9731633"
                return ""
            _sty = top50.style
            _apply = getattr(_sty, "map", None) or _sty.applymap     # pandas >= 2.1 uses .map
            st.dataframe(_apply(_cs, subset=["Anomaly_Score"]), width="stretch", height=360)
            buf = io.StringIO()
            top50.to_csv(buf, index=False)
            st.download_button("⬇️ Download CSV", buf.getvalue().encode(),
                               "anomaly_top50.csv", "text/csv")

        _section("Score a single customer", "anom")
        st.caption("Live scoring uses the Isolation Forest only (the autoencoder is used in the offline analysis).")
        cols_u = anomaly_bundle.get("cols_used", list(FEATURE_DEFAULTS.keys())[:12])
        sc1, sc2, sc3 = st.columns(3)
        fi = {}
        sdefs = {
            "Recency": (1,730,365,1), "Frequency": (1,200,4,1),
            "Monetary": (0,10000,300,10), "Return_Rate": (0.0,1.0,0.04,0.01),
            "Avg_Basket_Size": (1.0,50.0,3.2,0.1), "Max_Single_Order": (0,10000,250,10),
            "Monetary_Percentile": (0.0,1.0,0.50,0.01), "Purchase_Rate": (0.0,0.5,0.012,0.001),
            "Unique_Products": (1,200,12,1), "Days_Since_Purchase": (1,730,60,1),
            "Interpurchase_Std": (0.0,200.0,45.0,1.0), "Revenue_Per_Day": (0.0,50.0,1.8,0.1),
        }
        for i, col in enumerate(cols_u):
            if col in sdefs:
                mn, mx, dv, sv = sdefs[col]
                with [sc1, sc2, sc3][i % 3]:
                    fi[col] = st.number_input(col, float(mn), float(mx),
                                              float(dv), float(sv), key=f"a_{col}")

        if st.button("Calculate Anomaly Score", type="primary",
                     width="stretch", key="ascore_btn"):
            res = _score_anomaly(anomaly_bundle, fi)
            rc  = RISK_COLOURS.get(res["risk"], "#10B981")
            x1, x2, x3 = st.columns(3)
            with x1:
                _result_card("Risk Level", res["risk"], accent=rc)
            x2.metric("Anomaly Score", "n/a" if res.get("error") else f"{res['score']:.4f}")
            x3.metric("Status", "❔ Unknown" if res.get("error")
                      else ("⚠️ Flagged" if res["is_anomaly"] else "✅ Normal"))

            if res.get("error"):
                st.warning("The score could not be computed. Check the server log for details.")
            elif res["is_anomaly"]:
                st.error("This customer is flagged — review transaction history.")
            else:
                st.success("Customer behaviour is within the normal range.")

        with st.expander("Model details", expanded=False):
            p = _img("anomaly_reconstruction_error.png")
            if p: st.image(str(p), caption="Autoencoder training loss (offline analysis only)", width="stretch")
            p = _img("anomaly_top_customers.png")
            if p: st.image(str(p), caption="Top 20 Anomaly Profiles", width="stretch")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 4 — PRODUCT INTELLIGENCE
# ═════════════════════════════════════════════════════════════════════════════
with tab4:
    _banner("🛒 Product Intelligence",
            "Which products are bought together? FP-Growth market-basket rules on customer transactions.",
            "prod")

    if ar_bundle is None:
        st.warning("⏳ Run `run_association_rules_pipeline()` first.")
    else:
        arm = ar_bundle.get("metrics", {})
        k1, k2, k3, k4 = st.columns(4)
        with k1: _kpi("Total Rules",        f"{arm.get('n_rules_total',0):,}", accent="#F97316")
        with k2: _kpi("Products with Recs", f"{arm.get('n_products_with_recs',0):,}", accent="#F59E0B")
        with k3: _kpi("Avg Lift",           f"{arm.get('avg_lift',0):.2f}×", accent="#0F9D9A")
        with k4: _kpi("Max Lift",           f"{arm.get('max_lift',0):.2f}×", accent="#6C5CE7")

        _section("Cross-sell recommendation engine", "prod")
        st.caption("Enter a product name (partial match supported). Up to 5 suggestions are stored per product.")

        lookup = ar_bundle.get("lookup", {})
        # Only show clean single-product keys (not frozensets)
        samples = [k for k in lookup.keys()
                   if isinstance(k, str) and not k.startswith("frozenset")][:5]

        col_in, col_n = st.columns([3, 1])
        with col_in:
            product_input = st.text_input(
                "Product", placeholder="e.g. HEART, LANTERN, CANDLE, ALARM CLOCK",
                key="ar_input", label_visibility="collapsed"
            )
        with col_n:
            top_n = st.selectbox("Top N", [3, 5], index=1, label_visibility="collapsed")

        if samples:
            st.caption(f"Try: {' · '.join(samples[:5])}")

        if product_input:
            recs = _get_recommendations(ar_bundle, product_input, top_n)
            if recs:
                st.markdown(f"**Recommendations for '{product_input.upper()}'**")
                rec_colours = ["#F97316", "#0F9D9A", "#6C5CE7", "#2F80ED", "#F2545B"]
                for i, r in enumerate(recs):
                    lift_val = r.get("lift", 0)
                    lcolor   = "#0F9D9A" if lift_val > 5 else ("#F97316" if lift_val > 2 else "#6B7690")
                    bcolor   = rec_colours[i % len(rec_colours)]
                    st.markdown(
                        f'<div class="rec-item" style="border-left-color:{bcolor}">'
                        f'<div class="rec-name">#{i+1} &nbsp; {r["product"][:55]}</div>'
                        f'<div class="rec-stats">'
                        f'Confidence {r.get("confidence",0)*100:.1f}% &nbsp;·&nbsp; '
                        f'<span style="color:{lcolor};font-weight:800">Lift {lift_val:.2f}×</span> &nbsp;·&nbsp; '
                        f'Support {r.get("support",0)*100:.1f}%'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.warning(f"No results for '{product_input}'. Try one of the product names listed above.")

        _section("Rule analysis", "prod")
        p1, p2 = st.columns(2)
        with p1:
            p = _img("ar_support_confidence.png")
            if p: st.image(str(p), caption="Support vs Confidence", width="stretch")
            else: st.info("Run association rules pipeline to generate plots.")
        with p2:
            p = _img("ar_lift_heatmap.png")
            if p: st.image(str(p), caption="Lift Matrix — Top 15 Products", width="stretch")

        p3, p4 = st.columns(2)
        with p3:
            p = _img("ar_top_rules_bar.png")
            if p: st.image(str(p), caption="Top 20 Rules by Lift", width="stretch")
        with p4:
            p = _img("ar_segment_comparison.png")
            if p: st.image(str(p), caption="Product affinity by customer segment", width="stretch")

        _section("Full rules table", "prod")
        rules_df = load_csv("association_rules.csv")
        if rules_df is not None:
            st.dataframe(rules_df.sort_values("lift", ascending=False).head(100).round(4),
                         width="stretch", height=320)
            buf = io.StringIO()
            rules_df.to_csv(buf, index=False)
            st.download_button("⬇️ Download Rules CSV",
                               buf.getvalue().encode(), "association_rules.csv", "text/csv")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 5 — BATCH OPERATIONS
# ═════════════════════════════════════════════════════════════════════════════
with tab5:
    _banner("📂 Batch Operations",
            "Upload a customer CSV and get CLV, segment and anomaly risk for every customer in one run.",
            "batch")

    uploaded = st.file_uploader(
        "Upload CSV (columns named like the 16 model features)", type=["csv"],
        label_visibility="collapsed"
    )

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded, encoding="ISO-8859-1")
            st.success(f"Loaded {len(df):,} customers from `{uploaded.name}`")

            missing_cols = [c for c in FEATURE_COLS if c not in df.columns]
            if missing_cols:
                st.warning(
                    f"{len(missing_cols)} of the 16 model features are missing from your file and will be "
                    f"filled with typical default values: {', '.join(missing_cols)}. "
                    f"Predictions then reflect those defaults rather than your customers."
                )

            opt1, opt2 = st.columns(2)
            with opt1:
                run_seg  = st.checkbox("Include segment assignment", value=True)
            with opt2:
                run_anom = st.checkbox("Include anomaly scoring (Isolation Forest only)", value=False)

            if st.button("▶️ Run Batch Analysis", type="primary", width="stretch"):
                with st.spinner("Running…"):
                    result_df, dollar_preds = _batch_predict(model, df)

                    if run_seg and seg_bundle is not None:
                        result_df["K_Segment"] = _assign_clusters_batch(result_df, seg_bundle)

                    if run_anom and anomaly_bundle is not None:
                        scores = _score_anomaly_batch(anomaly_bundle, result_df)
                        result_df["Anomaly_Score"] = np.round(scores, 4)
                        result_df["Risk"] = [
                            "⚪ Unknown" if np.isnan(s) else _risk_label(s, short=True)
                            for s in scores
                        ]

                _section("Summary", "batch")
                b1, b2, b3, b4 = st.columns(4)
                with b1: _kpi("Customers",     f"{len(result_df):,}", accent="#2F80ED")
                with b2: _kpi("Avg CLV",       f"${dollar_preds.mean():,.0f}", accent="#0F9D9A")
                with b3: _kpi("Total Revenue", f"${dollar_preds.sum():,.0f}", accent="#6C5CE7")
                with b4: _kpi("Whales",
                               f"{(dollar_preds >= SEGMENT_P80).sum():,}",
                               f"{(dollar_preds >= SEGMENT_P80).mean()*100:.1f}%",
                               accent="#F97316")

                _section("Results preview", "batch")
                id_col  = next((c for c in ["Customer ID", "Customer_ID", "CustomerID"]
                                if c in result_df.columns), None)
                preview = ([id_col] if id_col else []) + ["CLV_Predicted_90d", "CLV_Low", "CLV_High", "Segment"]
                if "K_Segment"     in result_df.columns: preview.append("K_Segment")
                if "Anomaly_Score" in result_df.columns: preview += ["Anomaly_Score", "Risk"]
                st.dataframe(result_df[preview].head(50), width="stretch")

                _section("Segment breakdown", "batch")
                seg_col = "K_Segment" if "K_Segment" in result_df.columns else "Segment"
                seg_agg = (result_df.groupby(seg_col)["CLV_Predicted_90d"]
                           .agg(N="count", Avg_CLV="mean", Total_CLV="sum")
                           .reset_index())
                seg_agg["Revenue_%"] = (seg_agg["Total_CLV"] / seg_agg["Total_CLV"].sum() * 100).round(1)
                st.dataframe(seg_agg.round(2), width="stretch")

                buf = io.StringIO()
                result_df.to_csv(buf, index=False)
                st.download_button(
                    "⬇️ Download Results",
                    data=buf.getvalue().encode(),
                    file_name="batch_results.csv",
                    mime="text/csv",
                    width="stretch",
                    type="primary",
                )

        except Exception as e:
            logger.exception("Batch analysis failed")
            st.error(f"Could not process the file ({type(e).__name__}). Check that it is a CSV with numeric feature columns.")