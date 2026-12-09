"""Interactive Executive Dashboard for E-Commerce Purchase Intent & XAI."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config.settings import get_settings
from src.data.loader import load_sessions_data
from src.explain.explainer import PurchaseIntentExplainer

st.set_page_config(
    page_title="Purchase Intent XAI | Conversion Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Warm Linen Beige + Lively Accents + Full Contrast & Smooth Animations CSS
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Warm Linen Beige Main Canvas */
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: linear-gradient(155deg, #F7F3EC 0%, #F2ECE1 55%, #EDE5D6 100%) !important;
        color: #1C1917 !important;
    }

    [data-testid="stHeader"] {
        background: rgba(247, 243, 236, 0.88) !important;
        backdrop-filter: blur(10px);
    }

    /* Crisp Espresso Charcoal Text Across All Elements */
    h1, h2, h3, h4, p, span, label, div,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"] {
        color: #1C1917 !important;
    }

    [data-testid="stWidgetLabel"] p {
        font-weight: 700 !important;
        font-size: 0.88rem !important;
        color: #292524 !important;
    }

    [data-testid="stMetric"] {
        background-color: #FDFBF7 !important;
        border: 1px solid #E0D6C5 !important;
        border-radius: 14px !important;
        padding: 14px 18px !important;
        box-shadow: 0 4px 12px rgba(28, 25, 23, 0.04) !important;
    }

    [data-testid="stMetricValue"] {
        color: #1C1917 !important;
        font-weight: 800 !important;
    }

    [data-testid="stMetricLabel"] p {
        color: #57534E !important;
        font-weight: 700 !important;
    }

    /* Inline Code Pills (e.g., PageValues) */
    code {
        background-color: #FEF3C7 !important;
        color: #92400E !important;
        border: 1px solid #FCD34D !important;
        padding: 2px 8px !important;
        border-radius: 6px !important;
        font-weight: 700 !important;
    }

    /* Fix ALL Hover Tooltips & Popovers (No Black Boxes!) */
    [data-baseweb="tooltip"],
    [data-baseweb="tooltip"] > div,
    [role="tooltip"],
    [data-testid="stTooltipContent"] {
        background-color: #FDFBF7 !important;
        color: #1C1917 !important;
        border: 1px solid #D6CCBA !important;
        border-radius: 10px !important;
        box-shadow: 0 10px 26px -4px rgba(28, 25, 23, 0.16) !important;
        font-weight: 600 !important;
    }

    [data-baseweb="tooltip"] *,
    [role="tooltip"] * {
        color: #1C1917 !important;
        background-color: transparent !important;
    }

    /* Warm Sand Sidebar */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div {
        background-color: #EFE9DE !important;
        border-right: 1px solid #DED5C5 !important;
    }
    [data-testid="stSidebar"] * {
        color: #1C1917 !important;
    }

    /* Warm Ivory Inputs, Number Boxes & Dropdowns */
    [data-testid="stNumberInput"] div,
    [data-testid="stNumberInputContainer"],
    [data-testid="stNumberInputContainer"] > div,
    [data-baseweb="input"],
    [data-baseweb="input"] > div,
    [data-baseweb="base-input"],
    [data-baseweb="select"] > div {
        background-color: #FDFBF7 !important;
        border-color: #D6CCBA !important;
        border-radius: 10px !important;
        color: #1C1917 !important;
    }

    input, input[type="number"], input[type="text"],
    [data-baseweb="select"] span,
    [data-baseweb="select"] div {
        background-color: transparent !important;
        color: #1C1917 !important;
        -webkit-text-fill-color: #1C1917 !important;
        font-weight: 700 !important;
    }

    [data-testid="stNumberInputStepDown"],
    [data-testid="stNumberInputStepUp"] {
        background-color: #E7DFD0 !important;
        color: #1C1917 !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="popover"] > div,
    [role="listbox"],
    [data-baseweb="menu"] ul,
    [data-baseweb="menu"] li,
    [role="option"] {
        background-color: #FDFBF7 !important;
        color: #1C1917 !important;
    }

    [role="option"]:hover {
        background-color: #EFE7D9 !important;
    }

    /* File Uploader & Download Button */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #FDFBF7 !important;
        border: 1.5px dashed #C7B9A1 !important;
        border-radius: 14px !important;
    }

    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stDownloadButton"] button {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 8px 18px !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.22) !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }

    [data-testid="stDownloadButton"] button p,
    [data-testid="stFileUploaderDropzone"] button p {
        color: #FFFFFF !important;
    }

    [data-testid="stDownloadButton"] button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 18px rgba(37, 99, 235, 0.30) !important;
    }

    /* Keyframe Animations */
    @keyframes fadeSlideUp {
        0% { opacity: 0; transform: translateY(14px); }
        100% { opacity: 1; transform: translateY(0); }
    }

    @keyframes pulseLive {
        0% { box-shadow: 0 0 0 0 rgba(5, 150, 105, 0.65); }
        70% { box-shadow: 0 0 0 8px rgba(5, 150, 105, 0); }
        100% { box-shadow: 0 0 0 0 rgba(5, 150, 105, 0); }
    }

    /* Lively Warm Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, #FDFBF7 0%, #FEF3C7 48%, #DCFCE7 100%);
        border: 1px solid #E5D5B7;
        border-radius: 18px;
        padding: 24px 30px;
        margin-bottom: 22px;
        box-shadow: 0 10px 28px -8px rgba(180, 83, 9, 0.12);
        animation: fadeSlideUp 0.45s ease-out forwards;
    }

    .live-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: #ECFDF5;
        border: 1px solid #6EE7B7;
        color: #065F46 !important;
        font-size: 0.76rem;
        font-weight: 800;
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 10px;
        letter-spacing: 0.04em;
    }

    .live-dot {
        width: 8px;
        height: 8px;
        background-color: #059669;
        border-radius: 50%;
        display: inline-block;
        animation: pulseLive 1.8s infinite;
    }

    /* Animated Warm KPI Cards */
    .kpi-card {
        background-color: #FDFBF7;
        border: 1px solid #E0D6C5;
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 6px 18px -6px rgba(28, 25, 23, 0.08);
        transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.25s ease, border-color 0.25s ease;
        animation: fadeSlideUp 0.55s ease-out forwards;
    }

    .kpi-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 16px 30px -10px rgba(217, 119, 6, 0.20);
        border-color: #F59E0B;
    }

    .kpi-label {
        font-size: 0.76rem;
        font-weight: 800;
        color: #57534E !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #1C1917 !important;
        margin-top: 6px;
        line-height: 1.2;
    }

    .kpi-sub {
        font-size: 0.82rem;
        color: #059669 !important;
        font-weight: 700;
        margin-top: 6px;
    }

    /* Warm Pill Tabs */
    [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #E6DEC8;
        padding: 6px;
        border-radius: 14px;
    }

    [data-baseweb="tab"] {
        border-radius: 10px !important;
        padding: 8px 16px !important;
        font-weight: 700 !important;
        color: #44403C !important;
        transition: all 0.2s ease !important;
    }

    [aria-selected="true"] {
        background-color: #FDFBF7 !important;
        color: #B45309 !important;
        box-shadow: 0 3px 10px rgba(28, 25, 23, 0.09) !important;
    }

    /* Warm Styled Data Tables */
    .warm-table-wrap {
        width: 100%;
        overflow-x: auto;
        background-color: #FDFBF7;
        border: 1px solid #E0D6C5;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(28, 25, 23, 0.05);
        margin-bottom: 16px;
        animation: fadeSlideUp 0.5s ease-out forwards;
    }

    .warm-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.88rem;
        color: #1C1917;
    }

    .warm-table thead tr {
        background: linear-gradient(90deg, #EFE7D9 0%, #F5EFE4 100%);
        border-bottom: 1.5px solid #D6CCBA;
    }

    .warm-table th {
        padding: 11px 14px;
        text-align: left;
        font-weight: 800;
        color: #292524;
        white-space: nowrap;
    }

    .warm-table td {
        padding: 10px 14px;
        border-bottom: 1px solid #EDE5D6;
        color: #1C1917;
        font-weight: 500;
        white-space: nowrap;
    }

    .warm-table tbody tr:nth-child(even) {
        background-color: #F9F6F0;
    }

    .warm-table tbody tr:hover {
        background-color: #FEF3C7;
        transition: background-color 0.18s ease;
    }

    /* Animated Probability Gauge */
    .gauge-wrapper {
        background: #FDFBF7;
        border: 1px solid #E0D6C5;
        border-radius: 16px;
        padding: 18px 22px;
        margin: 14px 0 20px 0;
        box-shadow: 0 6px 18px rgba(28, 25, 23, 0.06);
        animation: fadeSlideUp 0.45s ease-out forwards;
    }

    .gauge-track {
        width: 100%;
        height: 15px;
        background-color: #E6DEC8;
        border-radius: 999px;
        overflow: hidden;
        margin-top: 10px;
    }

    .gauge-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.55s cubic-bezier(0.22, 1, 0.36, 1);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_warm_table(df: pd.DataFrame) -> None:
    """Render a crisp, high-contrast warm-ivory HTML table with hover highlights."""
    html_table = df.to_html(index=False, classes="warm-table", border=0)
    st.markdown(f'<div class="warm-table-wrap">{html_table}</div>', unsafe_allow_html=True)


def apply_warm_chart_style(fig: go.Figure, height: int = 400) -> go.Figure:
    """Style every Plotly chart with warm ivory card surface, dark typography, and light hover tooltips."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FDFBF7",
        plot_bgcolor="#F7F3EC",
        font=dict(color="#1C1917", family="Plus Jakarta Sans, sans-serif", size=12),
        title_font=dict(color="#1C1917", size=15),
        legend=dict(font=dict(color="#1C1917"), bgcolor="rgba(253,251,247,0.9)"),
        hoverlabel=dict(
            bgcolor="#FDFBF7",
            bordercolor="#D6CCBA",
            font=dict(color="#1C1917", family="Plus Jakarta Sans, sans-serif", size=12),
        ),
        xaxis=dict(
            gridcolor="#E6DEC8",
            tickfont=dict(color="#292524"),
            title_font=dict(color="#1C1917"),
        ),
        yaxis=dict(
            gridcolor="#E6DEC8",
            tickfont=dict(color="#292524"),
            title_font=dict(color="#1C1917"),
        ),
        height=height,
        margin=dict(l=20, r=20, t=52, b=20),
    )
    return fig


@st.cache_resource
def load_engine() -> tuple[PurchaseIntentExplainer, dict]:
    settings = get_settings(PROJECT_ROOT / "src/config/config.yaml")
    explainer = PurchaseIntentExplainer(settings=settings)
    meta_path = PROJECT_ROOT / "models/deployment_metadata.json"
    with meta_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return explainer, metadata


@st.cache_data
def load_reports() -> dict[str, pd.DataFrame]:
    models_dir = PROJECT_ROOT / "models"
    return {
        "comparison": pd.read_csv(models_dir / "model_comparison.csv"),
        "imbalance": pd.read_csv(models_dir / "imbalance_benchmark.csv"),
        "ablation": pd.read_csv(models_dir / "page_values_ablation.csv"),
        "threshold": pd.read_csv(models_dir / "threshold_curve.csv"),
    }


@st.cache_data
def get_global_shap_data(_explainer: PurchaseIntentExplainer) -> pd.DataFrame:
    sample_subset = _explainer.X_background_raw.head(120)
    global_df, _, _ = _explainer.compute_global_shap(X_sample=sample_subset)
    return global_df


explainer, metadata = load_engine()
reports = load_reports()

# Sidebar Controls
st.sidebar.markdown("## 🛍️ Purchase Intent XAI")
st.sidebar.caption("Conversion Propensity & Explainability Studio")
st.sidebar.divider()

default_thresh = float(metadata.get("optimal_threshold", 0.23))
active_threshold = st.sidebar.slider(
    "Decision Probability Cutoff",
    min_value=0.05,
    max_value=0.90,
    value=default_thresh,
    step=0.01,
    help="Adjust probability cutoff to balance Buyer Capture (Recall) vs. Promo Cost.",
)

conv_value = st.sidebar.number_input(
    "Conversion Value (₹)",
    min_value=100.0,
    max_value=50000.0,
    value=float(metadata.get("conversion_value", 2000.0)),
    step=100.0,
)
interv_cost = st.sidebar.number_input(
    "Intervention / Coupon Cost (₹)",
    min_value=0.0,
    max_value=5000.0,
    value=float(metadata.get("intervention_cost", 150.0)),
    step=25.0,
)

st.sidebar.divider()
st.sidebar.markdown(
    f"""
    <div style="background:#FDFBF7; border:1px solid #D6CCBA; border-radius:14px; padding:15px; box-shadow: 0 4px 12px rgba(28,25,23,0.05);">
        <div style="font-size:0.75rem; font-weight:800; color:#B45309; letter-spacing:0.04em;">ACTIVE CHAMPION</div>
        <div style="font-size:1.15rem; font-weight:800; color:#1C1917; margin:3px 0 8px 0;">{metadata['best_model_name']}</div>
        <div style="font-size:0.84rem; color:#292524;">• Optimal Cutoff: <b>{default_thresh:.2f}</b></div>
        <div style="font-size:0.84rem; color:#292524;">• Test PR-AUC: <b>{metadata['metrics_at_optimal']['pr_auc']:.3f}</b></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Lively Warm Hero Banner
st.markdown(
    """
    <div class="hero-card">
        <div class="live-badge"><span class="live-dot"></span> LIVE SHAP + LIME ENGINE ACTIVE</div>
        <h2 style="margin:0; color:#1C1917; font-weight:800;">🛍️ E-Commerce Purchase Intent & Explainable AI Studio</h2>
        <p style="margin:6px 0 0 0; color:#44403C; font-size:0.96rem;">
            Real-time propensity scoring across <b>12,000</b> sessions, profit-calibrated intervention thresholds,
            and transparent feature attributions.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top Animated KPI Row
metrics = metadata["metrics_at_optimal"]
profit_gain = float(metadata["net_profit"]) - float(metadata["baseline_profit_at_05"])

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Champion Algorithm</div>
            <div class="kpi-value">{metadata['best_model_name']}</div>
            <div class="kpi-sub">PR-AUC: {metrics['pr_auc']:.3f} • ROC-AUC: {metrics['roc_auc']:.3f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Buyer Capture (Recall)</div>
            <div class="kpi-value">{metrics['recall']*100:.1f}%</div>
            <div class="kpi-sub">Precision: {metrics['precision']*100:.1f}% at cutoff {default_thresh:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Expected Net Profit (Test)</div>
            <div class="kpi-value">₹{metadata['net_profit']:,.0f}</div>
            <div class="kpi-sub">+₹{profit_gain:,.0f} vs default 0.50 cutoff</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col4:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Baseline Conversion</div>
            <div class="kpi-value">15.72%</div>
            <div class="kpi-sub">1,886 buyers / 12,000 sessions</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Model Benchmark & ROI",
        "🔍 Live Session XAI Simulator",
        "🧠 Global Drivers & Leakage Audit",
        "📂 Batch Session Scoring",
    ]
)

# TAB 1: Model Benchmark & ROI Simulator
with tab1:
    c1, c2 = st.columns([1.28, 1.0])
    with c1:
        st.subheader("6-Algorithm Stratified Benchmark Leaderboard")
        comp_df = reports["comparison"][
            [
                "model",
                "cv_pr_auc",
                "test_pr_auc",
                "test_roc_auc",
                "optimal_threshold",
                "test_recall",
                "test_precision",
                "expected_net_profit",
            ]
        ].copy()
        comp_df.columns = [
            "Model",
            "CV PR-AUC",
            "Test PR-AUC",
            "ROC-AUC",
            "Cutoff",
            "Recall",
            "Precision",
            "Net Profit",
        ]
        comp_df["CV PR-AUC"] = comp_df["CV PR-AUC"].map("{:.4f}".format)
        comp_df["Test PR-AUC"] = comp_df["Test PR-AUC"].map("{:.4f}".format)
        comp_df["ROC-AUC"] = comp_df["ROC-AUC"].map("{:.4f}".format)
        comp_df["Cutoff"] = comp_df["Cutoff"].map("{:.2f}".format)
        comp_df["Recall"] = comp_df["Recall"].map("{:.1%}".format)
        comp_df["Precision"] = comp_df["Precision"].map("{:.1%}".format)
        comp_df["Net Profit"] = comp_df["Net Profit"].map("₹{:,.0f}".format)
        render_warm_table(comp_df)

        fig_pr = go.Figure()
        palette = ["#2563EB", "#059669", "#D97706", "#7C3AED", "#DB2777", "#0891B2"]
        for (m_name, cdata), color in zip(metadata["curves_data"].items(), palette):
            fig_pr.add_trace(
                go.Scatter(
                    x=cdata["pr_recall"],
                    y=cdata["pr_precision"],
                    mode="lines",
                    name=m_name,
                    line=dict(width=2.8, color=color),
                )
            )
        fig_pr.update_layout(
            title="Precision-Recall Curves (Primary Imbalance Metric)",
            xaxis_title="Recall (Buyers Captured)",
            yaxis_title="Precision",
        )
        st.plotly_chart(apply_warm_chart_style(fig_pr, height=380), use_container_width=True, theme=None)

    with c2:
        st.subheader("Dynamic Business-Value Threshold Curve")
        t_df = reports["threshold"].copy()
        t_df["dynamic_profit"] = (t_df["captured_buyers"] * conv_value) - (
            t_df["targeted_sessions"] * interv_cost
        )
        best_row = t_df.loc[t_df["dynamic_profit"].idxmax()]
        active_row = t_df.loc[(t_df["threshold"] - active_threshold).abs().idxmin()]

        fig_roi = px.line(
            t_df,
            x="threshold",
            y="dynamic_profit",
            labels={"threshold": "Probability Cutoff", "dynamic_profit": "Expected Net Profit (₹)"},
            title=f"Net Profit Curve (Peak ₹{best_row['dynamic_profit']:,.0f} at {best_row['threshold']:.2f})",
        )
        fig_roi.update_traces(line=dict(color="#059669", width=3.2))
        fig_roi.add_vline(x=active_threshold, line_dash="dash", line_color="#D97706")
        st.plotly_chart(apply_warm_chart_style(fig_roi, height=390), use_container_width=True, theme=None)

        st.markdown(
            f"""
            <div style="background:#ECFDF5; border:1px solid #6EE7B7; border-radius:14px; padding:15px 18px; color:#065F46; font-weight:600; box-shadow: 0 4px 12px rgba(5,150,105,0.08);">
                At Active Cutoff <b>{active_threshold:.2f}</b>: Captures <b>{active_row['recall']*100:.1f}%</b> of buyers
                ({int(active_row['captured_buyers'])} buyers out of {int(active_row['targeted_sessions'])} alerts)
                → Expected Net Value: <b>₹{active_row['dynamic_profit']:,.0f}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

# TAB 2: Live Session XAI Simulator
with tab2:
    st.subheader("Simulate a Live Visitor Session & Inspect Local SHAP + LIME Drivers")
    col_in1, col_in2, col_in3, col_in4 = st.columns(4)

    with col_in1:
        prod_pages = st.slider("Product Pages Viewed", 0, 150, 26)
        prod_dur = st.slider("Product Duration (sec)", 0.0, 5000.0, 920.0, step=20.0)
        admin_pages = st.slider("Admin / Checkout Pages", 0, 20, 2)
        admin_dur = st.slider("Admin Duration (sec)", 0.0, 600.0, 45.0, step=5.0)

    with col_in2:
        info_pages = st.slider("Info Pages Viewed", 0, 15, 0)
        info_dur = st.slider("Info Duration (sec)", 0.0, 500.0, 0.0, step=10.0)
        bounce_rate = st.slider("Bounce Rate", 0.0, 0.20, 0.008, step=0.002, format="%.3f")
        exit_rate = st.slider("Exit Rate", 0.0, 0.20, 0.018, step=0.002, format="%.3f")

    with col_in3:
        page_values = st.slider("PageValues (Checkout Signal)", 0.0, 150.0, 42.0, step=1.0)
        special_day = st.selectbox("Special Day Proximity", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], index=0)
        month = st.selectbox(
            "Month",
            ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
            index=8,
        )
        visitor_type = st.selectbox(
            "Visitor Type",
            ["Returning_Visitor", "New_Visitor", "Other"],
            index=0,
        )

    with col_in4:
        weekend = st.checkbox("Weekend Session", value=False)
        os_id = st.selectbox("Operating System ID", ["1", "2", "3", "4", "5", "6", "7", "8"], index=1)
        browser_id = st.selectbox("Browser ID", [str(i) for i in range(1, 14)], index=1)
        region_id = st.selectbox("Region ID", [str(i) for i in range(1, 10)], index=0)
        traffic_id = st.selectbox("Traffic Source ID", [str(i) for i in range(1, 21)], index=1)

    sim_df = pd.DataFrame(
        [
            {
                "Administrative": admin_pages,
                "Administrative_Duration": admin_dur,
                "Informational": info_pages,
                "Informational_Duration": info_dur,
                "ProductRelated": prod_pages,
                "ProductRelated_Duration": prod_dur,
                "BounceRates": bounce_rate,
                "ExitRates": exit_rate,
                "PageValues": page_values,
                "SpecialDay": special_day,
                "Month": month,
                "OperatingSystems": os_id,
                "Browser": browser_id,
                "Region": region_id,
                "TrafficType": traffic_id,
                "VisitorType": visitor_type,
                "Weekend": str(weekend),
            }
        ]
    )

    exp = explainer.explain_session(sim_df, top_k=8)
    prob_pct = exp.purchase_probability * 100
    will_convert = exp.purchase_probability >= active_threshold
    bar_color = "#059669" if will_convert else "#D97706"
    badge_bg = "#ECFDF5" if will_convert else "#FEF3C7"
    badge_border = "#6EE7B7" if will_convert else "#FCD34D"
    badge_text_color = "#065F46" if will_convert else "#92400E"
    decision_label = (
        "✅ HIGH PURCHASE INTENT — Trigger Retention Offer / Live Chat"
        if will_convert
        else "⏸️ LOW INTENT — Hold Promo Budget"
    )

    st.markdown(
        f"""
        <div class="gauge-wrapper">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div>
                    <span style="font-size:0.80rem; font-weight:800; color:#57534E; text-transform:uppercase; letter-spacing:0.04em;">Live Conversion Propensity</span>
                    <div style="font-size:1.9rem; font-weight:800; color:#1C1917;">{prob_pct:.1f}%
                        <span style="font-size:0.95rem; font-weight:700; color:#57534E;">(Cutoff: {active_threshold*100:.0f}%)</span>
                    </div>
                </div>
                <div style="background:{badge_bg}; border:1px solid {badge_border}; color:{badge_text_color}; font-weight:800; padding:9px 18px; border-radius:12px;">
                    {decision_label}
                </div>
            </div>
            <div class="gauge-track">
                <div class="gauge-fill" style="width:{min(max(prob_pct, 2.0), 100.0):.1f}%; background:{bar_color};"></div>
            </div>
            <div style="margin-top:10px; font-size:0.88rem; color:#292524; font-weight:500;">{exp.summary_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    xai_col1, xai_col2 = st.columns(2)
    with xai_col1:
        fig_shap_local = px.bar(
            exp.shap_contributions.iloc[::-1],
            x="shap_impact",
            y="feature",
            orientation="h",
            color="direction",
            color_discrete_map={
                "Increases Intent (+)": "#059669",
                "Decreases Intent (-)": "#DC2626",
            },
            title="Local SHAP Feature Contributions",
        )
        st.plotly_chart(apply_warm_chart_style(fig_shap_local, height=400), use_container_width=True, theme=None)

    with xai_col2:
        fig_lime_local = px.bar(
            exp.lime_contributions.iloc[::-1],
            x="lime_weight",
            y="rule",
            orientation="h",
            color="direction",
            color_discrete_map={
                "Increases Intent (+)": "#2563EB",
                "Decreases Intent (-)": "#D97706",
            },
            title="Local LIME Surrogate Feature Rules",
        )
        st.plotly_chart(apply_warm_chart_style(fig_lime_local, height=400), use_container_width=True, theme=None)

# TAB 3: Global Drivers & Leakage Ablation
with tab3:
    g1, g2 = st.columns([1.2, 1.0])
    with g1:
        st.subheader("Global SHAP Feature Importance (Top 15)")
        global_shap = get_global_shap_data(explainer).head(15)
        fig_g = px.bar(
            global_shap.iloc[::-1],
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            color="mean_abs_shap",
            color_continuous_scale="YlOrBr",
            title="Mean |SHAP Value| Across Validation Sessions",
        )
        st.plotly_chart(apply_warm_chart_style(fig_g, height=440), use_container_width=True, theme=None)

    with g2:
        st.subheader("PageValues Deployment-Leakage Ablation")
        st.write(
            "Comparing Full-Session scoring (with `PageValues`) against Early-Session scoring (without `PageValues`):"
        )
        abl_df = reports["ablation"].copy()
        abl_df.columns = ["Scenario", "Includes PageValues", "Test PR-AUC", "Test ROC-AUC"]
        abl_df["Includes PageValues"] = abl_df["Includes PageValues"].map(lambda x: "Yes" if x else "No")
        abl_df["Test PR-AUC"] = abl_df["Test PR-AUC"].map("{:.4f}".format)
        abl_df["Test ROC-AUC"] = abl_df["Test ROC-AUC"].map("{:.4f}".format)
        render_warm_table(abl_df)

        st.subheader("Class-Imbalance Strategy Benchmark (5-Fold CV)")
        imb_df = reports["imbalance"].copy()
        imb_df.columns = ["Strategy", "CV PR-AUC", "CV Std", "CV ROC-AUC", "CV F1"]
        for col in ["CV PR-AUC", "CV Std", "CV ROC-AUC", "CV F1"]:
            imb_df[col] = imb_df[col].map("{:.4f}".format)
        render_warm_table(imb_df)

# TAB 4: Batch Scoring
with tab4:
    st.subheader("Batch Score Visitor Sessions & Download Predictions")
    uploaded = st.file_uploader("Upload Session CSV (or leave empty to score 50 sample sessions)", type=["csv"])

    if uploaded is not None:
        raw_batch = pd.read_csv(uploaded)
    else:
        settings = get_settings(PROJECT_ROOT / "src/config/config.yaml")
        raw_batch = load_sessions_data(
            csv_path=PROJECT_ROOT / settings.paths.dataset_csv, settings=settings
        ).head(50)

    feature_cols = get_settings(PROJECT_ROOT / "src/config/config.yaml").data.all_feature_columns
    X_batch = raw_batch[feature_cols].copy()
    for id_col in ("OperatingSystems", "Browser", "Region", "TrafficType"):
        X_batch[id_col] = X_batch[id_col].astype(str)
    X_batch["Weekend"] = X_batch["Weekend"].astype(str)

    batch_probs = explainer.pipeline.predict_proba(X_batch)[:, 1]
    scored_df = raw_batch.copy()
    scored_df["Purchase_Probability"] = np.round(batch_probs, 4)
    scored_df["Recommended_Action"] = np.where(
        batch_probs >= active_threshold,
        "Trigger Retention Offer",
        "No Intervention",
    )

    st.metric(
        "High-Intent Sessions Flagged",
        f"{int((batch_probs >= active_threshold).sum())} / {len(scored_df)}",
    )
    render_warm_table(scored_df.head(20))

    csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Scored Sessions CSV",
        data=csv_bytes,
        file_name="scored_purchase_intent_sessions.csv",
        mime="text/csv",
    )