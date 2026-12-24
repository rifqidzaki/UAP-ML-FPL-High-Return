"""FPL High Return Predictor — Editorial Football Analytics Streamlit Web Application."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import CORE_FEATURES, FEATURE_LABELS_ID, VALID_POSITIONS
from src.inference import FIGURES_DIR, FPLPredictorBundle

# ---------------------------------------------------------------------------
# Page configuration & bespoke Editorial Football Analytics CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="FPL High Return Predictor | UAP Machine Learning",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --plum: #37003C;
    --plum-soft: #F3EBF5;
    --emerald: #059669;
    --emerald-bg: #ECFDF5;
    --coral: #DC2626;
    --coral-bg: #FEF2F2;
    --amber: #D97706;
    --amber-bg: #FFFBEB;
    --ink: #111827;
    --muted: #6B7280;
    --border: #E5E7EB;
    --surface: #FFFFFF;
    --canvas: #F7F8FA;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--ink);
}

.stApp {
    background-color: var(--canvas);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

/* Editorial Masthead */
.masthead {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 4px solid var(--plum);
    border-radius: 10px;
    padding: 1.35rem 1.65rem;
    margin-bottom: 1.25rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
}

.masthead-kicker {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--plum);
    margin-bottom: 0.25rem;
}

.masthead-title {
    font-size: 1.65rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: var(--ink);
    margin: 0;
    line-height: 1.2;
}

.masthead-sub {
    font-size: 0.9rem;
    color: var(--muted);
    margin-top: 0.3rem;
    margin-bottom: 0;
}

.masthead-pills {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
}

.pill {
    background: var(--canvas);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.4rem 0.75rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
}

.pill span {
    color: var(--muted);
    font-weight: 500;
    margin-right: 0.25rem;
}

/* Editorial Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem;
    border-bottom: 1px solid var(--border);
    background: transparent;
    padding-bottom: 0;
}

.stTabs [data-baseweb="tab"] {
    height: 44px;
    padding: 0 1.15rem;
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--muted);
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
}

.stTabs [aria-selected="true"] {
    color: var(--plum) !important;
    border-bottom: 2.5px solid var(--plum) !important;
    background: transparent !important;
}

/* Prediction Cards */
.pred-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.15rem 1.25rem;
    height: 100%;
}

.pred-card.featured {
    border: 1.5px solid var(--plum);
    box-shadow: 0 2px 10px rgba(55, 0, 60, 0.06);
}

.pred-card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.65rem;
}

.pred-model-name {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--muted);
}

.pred-card.featured .pred-model-name {
    color: var(--plum);
}

.status-badge {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.03em;
}

.badge-high {
    background: var(--emerald-bg);
    color: var(--emerald);
    border: 1px solid #A7F3D0;
}

.badge-low {
    background: #F3F4F6;
    color: #4B5563;
    border: 1px solid #E5E7EB;
}

.pred-prob {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.05rem;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
}

.pred-meta {
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 0.4rem;
    font-variant-numeric: tabular-nums;
}

.prob-bar-track {
    width: 100%;
    height: 8px;
    background: #EEF0F4;
    border-radius: 999px;
    margin-top: 0.75rem;
    position: relative;
    overflow: visible;
}

.prob-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.25s ease;
}

.prob-thr-marker {
    position: absolute;
    top: -3px;
    width: 2px;
    height: 14px;
    background: var(--ink);
    border-radius: 1px;
}

/* Player Banner */
.player-banner {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin-bottom: 1rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
}

.pos-tag {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 800;
    padding: 0.16rem 0.5rem;
    border-radius: 5px;
    letter-spacing: 0.05em;
    margin-right: 0.45rem;
    vertical-align: middle;
}

.pos-GK  { background: #FEF3C7; color: #92400E; }
.pos-DEF { background: #DBEAFE; color: #1E40AF; }
.pos-MID { background: #EDE9FE; color: #5B21B6; }
.pos-FWD { background: #FEE2E2; color: #991B1B; }

.player-name {
    font-size: 1.22rem;
    font-weight: 800;
    color: var(--ink);
    vertical-align: middle;
}

.player-sub {
    font-size: 0.85rem;
    color: var(--muted);
    margin-top: 0.2rem;
}

.fixture-chip {
    background: var(--plum-soft);
    color: var(--plum);
    border: 1px solid #E5D4EA;
    border-radius: 7px;
    padding: 0.45rem 0.85rem;
    font-size: 0.84rem;
    font-weight: 700;
}

/* Section Card & Callouts */
.editorial-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.15rem 1.35rem;
    margin-bottom: 1rem;
}

.section-kicker {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--muted);
    margin-bottom: 0.25rem;
}

.section-heading {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--ink);
    margin-bottom: 0.55rem;
}

.insight-box {
    background: #F9FAFB;
    border-left: 3.5px solid var(--plum);
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    font-size: 0.86rem;
    line-height: 1.55;
    color: #1F2937;
    margin-top: 0.6rem;
}

.kpi-strip {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.85rem 1rem;
}

.kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
}

.kpi-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.35rem;
    font-weight: 600;
    color: var(--ink);
    margin-top: 0.15rem;
}

.kpi-note {
    font-size: 0.76rem;
    color: var(--muted);
    margin-top: 0.1rem;
}

/* Clean dataframe & metric spacing */
div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.75rem 1rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model FNN, XGBoost, dan SHAP explainer...")
def get_bundle() -> FPLPredictorBundle:
    return FPLPredictorBundle()


bundle = get_bundle()
test_df = bundle.test_season_df
preds_df = bundle.test_preds_df
metrics_summary = bundle.metrics_summary
dataset_summary = bundle.dataset_summary


# ---------------------------------------------------------------------------
# Helper rendering utilities
# ---------------------------------------------------------------------------
def render_pred_card(
    title: str,
    prob: float,
    threshold: float,
    pred_label: int,
    featured: bool = False,
    subtitle: str = "",
) -> str:
    pct = prob * 100.0
    thr_pct = threshold * 100.0
    bar_width = min(max(pct, 1.0), 100.0)
    bar_color = "#059669" if pred_label == 1 else "#6B7280"
    badge_cls = "badge-high" if pred_label == 1 else "badge-low"
    badge_txt = "HIGH RETURN (>=6 PTS)" if pred_label == 1 else "NON-HIGH RETURN"
    card_cls = "pred-card featured" if featured else "pred-card"
    return f"""
    <div class="{card_cls}">
        <div class="pred-card-head">
            <div class="pred-model-name">{title}</div>
            <span class="status-badge {badge_cls}">{badge_txt}</span>
        </div>
        <div class="pred-prob">{pct:.1f}%</div>
        <div class="prob-bar-track">
            <div class="prob-bar-fill" style="width:{bar_width:.1f}%; background:{bar_color};"></div>
            <div class="prob-thr-marker" style="left:{min(thr_pct, 99.0):.1f}%;" title="Ambang optimal {thr_pct:.1f}%"></div>
        </div>
        <div class="pred-meta">Ambang optimal: <strong>{thr_pct:.1f}%</strong>{f' · {subtitle}' if subtitle else ''}</div>
    </div>
    """


def render_kpi_box(label: str, value: str, note: str = "") -> str:
    return f"""
    <div class="kpi-strip">
        <div class="kpi-label">{label}</div>
        <div class="kpi-val">{value}</div>
        <div class="kpi-note">{note}</div>
    </div>
    """


def build_local_shap_chart(shap_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    sub = shap_df.head(top_n).iloc[::-1].copy()
    labels = [f"{r['label']}  ({r['value_str']})" for _, r in sub.iterrows()]
    colors = ["#059669" if v >= 0 else "#DC2626" for v in sub["shap_value"]]

    fig = go.Figure(
        go.Bar(
            x=sub["shap_value"],
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in sub["shap_value"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=11, color="#111827"),
            hovertemplate="<b>%{y}</b><br>SHAP (log-odds): %{x:+.4f}<extra></extra>",
        )
    )
    max_abs = max(float(sub["abs_shap"].max()), 0.15)
    fig.add_vline(x=0, line_width=1.2, line_color="#9CA3AF")
    fig.update_layout(
        height=395,
        margin=dict(l=10, r=55, t=12, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title="Kontribusi SHAP pada Log-Odds High Return (Hijau = Menaikkan, Merah = Menurunkan)",
            title_font=dict(size=11, color="#6B7280"),
            range=[-max_abs * 1.28, max_abs * 1.28],
            gridcolor="#ECEEF2",
            zeroline=False,
        ),
        yaxis=dict(tickfont=dict(size=11.5, color="#111827")),
        font=dict(family="Plus Jakarta Sans, sans-serif"),
    )
    return fig


def build_recent_form_chart(player_hist: pd.DataFrame, target_gw: int) -> go.Figure:
    recent = player_hist[player_hist["GW"] <= target_gw].sort_values("GW").tail(6)
    bar_colors = ["#059669" if p >= 6 else "#94A3B8" for p in recent["total_points"]]
    gw_labels = [f"GW {int(g)}" for g in recent["GW"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=gw_labels,
            y=recent["total_points"],
            name="Poin Aktual",
            marker_color=bar_colors,
            text=recent["total_points"],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Poin: %{y}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=gw_labels,
            y=recent["minutes"],
            name="Menit Bermain",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#37003C", width=2.2),
            marker=dict(size=6, color="#37003C"),
            hovertemplate="<b>%{x}</b><br>Menit: %{y}'<extra></extra>",
        )
    )
    fig.add_hline(
        y=6,
        line_dash="dot",
        line_color="#059669",
        line_width=1.4,
        annotation_text="Batas High Return (6 pts)",
        annotation_position="top left",
        annotation_font=dict(size=10.5, color="#059669"),
    )
    max_pts = max(int(recent["total_points"].max()) if len(recent) else 8, 8)
    fig.update_layout(
        height=395,
        margin=dict(l=10, r=15, t=24, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        yaxis=dict(title="Poin FPL", range=[0, max_pts + 3], gridcolor="#ECEEF2", title_font=dict(size=11)),
        yaxis2=dict(
            title="Menit",
            overlaying="y",
            side="right",
            range=[0, 115],
            showgrid=False,
            title_font=dict(size=11, color="#37003C"),
            tickfont=dict(color="#37003C"),
        ),
        font=dict(family="Plus Jakarta Sans, sans-serif"),
    )
    return fig


def summarize_shap_text(shap_df: pd.DataFrame, prob_ens: float, thr_ens: float) -> str:
    positives = shap_df[shap_df["shap_value"] > 0.01].head(2)
    negatives = shap_df[shap_df["shap_value"] < -0.01].sort_values("shap_value").head(2)
    pos_txt = ", ".join(
        [f"<strong>{r['label']}</strong> ({r['value_str']}, {r['shap_value']:+.2f})" for _, r in positives.iterrows()]
    )
    neg_txt = ", ".join(
        [f"<strong>{r['label']}</strong> ({r['value_str']}, {r['shap_value']:+.2f})" for _, r in negatives.iterrows()]
    )
    verdict = "berpotensi mencetak High Return" if prob_ens >= thr_ens else "cenderung berada di bawah ambang High Return"
    parts = [f"Berdasarkan konsensus Ensemble ({prob_ens*100:.1f}%), pemain ini <strong>{verdict}</strong> pada Gameweek berikutnya."]
    if pos_txt:
        parts.append(f"Pendorong positif utama: {pos_txt}.")
    if neg_txt:
        parts.append(f"Faktor penekan terbesar: {neg_txt}.")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Masthead
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="masthead">
        <div>
            <div class="masthead-kicker">Fantasy Premier League · UAP Machine Learning 7C · Universitas Muhammadiyah Malang</div>
            <h1 class="masthead-title">FPL High Return Predictor</h1>
            <p class="masthead-sub">Prediksi probabilitas pemain mencetak &ge; 6 poin pada Gameweek berikutnya menggunakan Feedforward Neural Network (FNN), XGBoost, dan Explainable AI (SHAP).</p>
        </div>
        <div class="masthead-pills">
            <div class="pill"><span>Dataset</span>{dataset_summary['total_labeled_rows']:,} baris</div>
            <div class="pill"><span>Fitur Inti</span>{dataset_summary['num_core_features']} fitur</div>
            <div class="pill"><span>Test Set</span>Musim 2025-26</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 4 Editorial Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_scout, tab_eval, tab_about = st.tabs(
    [
        "Prediksi & Explainable AI (SHAP)",
        "FPL Scout (Top Rekomendasi)",
        "Evaluasi & Perbandingan Model",
        "Metodologi & Dataset",
    ]
)

# ===========================================================================
# TAB 1: PLAYER PREDICTION + WHAT-IF SIMULATOR + LOCAL SHAP
# ===========================================================================
with tab_predict:
    # Prepare player catalog ranked by total 2025-26 points so popular stars appear first
    player_catalog = (
        test_df.groupby(["element", "name", "team", "position"], as_index=False)
        .agg(season_pts=("total_points", "sum"), max_val=("value", "max"))
        .sort_values("season_pts", ascending=False)
        .reset_index(drop=True)
    )
    player_catalog["display"] = player_catalog.apply(
        lambda r: f"{r['name']} — {r['team']} ({r['position']} · £{r['max_val']:.1f}m)", axis=1
    )

    # Top control bar
    c_sel1, c_sel2, c_sel3 = st.columns([2.4, 1.2, 1.3])
    with c_sel1:
        selected_display = st.selectbox(
            "Pilih Pemain Premier League (Musim 2025-26)",
            options=player_catalog["display"].tolist(),
            index=0,
            help="Diurutkan berdasarkan total poin musim 2025-26; ketik untuk mencari nama pemain atau klub.",
        )
    sel_row_meta = player_catalog[player_catalog["display"] == selected_display].iloc[0]
    sel_element = int(sel_row_meta["element"])
    player_hist = test_df[test_df["element"] == sel_element].sort_values("GW").reset_index(drop=True)
    available_gws = player_hist["GW"].astype(int).tolist()
    # Default to a mid-late GW (around GW 25 if present) so rolling 5-GW form is well populated
    default_gw_idx = min(len(available_gws) - 1, next((i for i, g in enumerate(available_gws) if g >= 24), len(available_gws) - 1))

    with c_sel2:
        selected_gw = st.selectbox(
            "Data Historis sampai GW",
            options=available_gws,
            index=default_gw_idx,
            format_func=lambda g: f"GW {g} → Prediksi GW {int(player_hist.loc[player_hist['GW'] == g, 'next_gw'].iloc[0])}",
        )

    with c_sel3:
        what_if_mode = st.toggle(
            "Aktifkan Simulasi What-If",
            value=False,
            help="Ubah skenario kandang/tandang, kekuatan lawan, atau statistik form untuk melihat perubahan prediksi dan SHAP secara real-time.",
        )

    base_row = player_hist[player_hist["GW"] == selected_gw].iloc[0]
    target_next_gw = int(base_row["next_gw"])
    features_input = {col: base_row[col] for col in CORE_FEATURES}

    # Optional interactive What-If controls
    if what_if_mode:
        st.markdown('<div class="section-kicker" style="margin-top:0.35rem;">Simulasi Skenario What-If (Real-Time)</div>', unsafe_allow_html=True)
        w1, w2, w3, w4 = st.columns(4)
        with w1:
            venue_choice = st.radio(
                "Lokasi Pertandingan GW Berikutnya",
                options=["Kandang (Home)", "Tandang (Away)"],
                index=0 if float(base_row["next_was_home"]) >= 0.5 else 1,
                horizontal=True,
            )
            features_input["next_was_home"] = 1.0 if venue_choice.startswith("Kandang") else 0.0
            features_input["next_opp_conceded_roll5"] = st.slider(
                "Rata-rata Kebobolan Lawan (5 Laga)",
                min_value=0.0,
                max_value=4.0,
                value=float(np.clip(base_row["next_opp_conceded_roll5"], 0.0, 4.0)),
                step=0.1,
            )
        with w2:
            features_input["mins_roll3"] = st.slider(
                "Rata-rata Menit Bermain (3 GW)",
                min_value=0.0,
                max_value=120.0,
                value=float(np.clip(base_row["mins_roll3"], 0.0, 120.0)),
                step=1.0,
            )
            features_input["last_gw_points"] = st.slider(
                "Poin GW Terakhir",
                min_value=-2.0,
                max_value=25.0,
                value=float(np.clip(base_row["last_gw_points"], -2.0, 25.0)),
                step=1.0,
            )
        with w3:
            features_input["xgi_roll3"] = st.slider(
                "Rata-rata xGI (3 GW)",
                min_value=0.0,
                max_value=2.5,
                value=float(np.clip(base_row["xgi_roll3"], 0.0, 2.5)),
                step=0.05,
            )
            features_input["ict_roll3"] = st.slider(
                "Rata-rata ICT Index (3 GW)",
                min_value=0.0,
                max_value=25.0,
                value=float(np.clip(base_row["ict_roll3"], 0.0, 25.0)),
                step=0.2,
            )
        with w4:
            features_input["value"] = st.slider(
                "Harga Pemain (£m)",
                min_value=3.5,
                max_value=16.0,
                value=float(np.clip(base_row["value"], 3.5, 16.0)),
                step=0.1,
            )
            features_input["xg_roll5"] = st.slider(
                "Rata-rata xG (5 GW)",
                min_value=0.0,
                max_value=2.0,
                value=float(np.clip(base_row["xg_roll5"], 0.0, 2.0)),
                step=0.05,
            )

        with st.expander("Pengaturan lanjutan (seluruh sisa fitur dari 18 fitur inti)"):
            a1, a2, a3, a4 = st.columns(4)
            with a1:
                features_input["position"] = st.selectbox(
                    "Posisi Pemain",
                    options=VALID_POSITIONS,
                    index=VALID_POSITIONS.index(str(base_row["position"])),
                )
                features_input["starts_roll3"] = st.slider(
                    "Rasio Starter (3 GW)", 0.0, 1.0, float(np.clip(base_row["starts_roll3"], 0.0, 1.0)), 0.05
                )
            with a2:
                features_input["pts_roll3"] = st.slider(
                    "Rata-rata Poin (3 GW)", 0.0, 18.0, float(np.clip(base_row["pts_roll3"], 0.0, 18.0)), 0.2
                )
                features_input["pts_roll5"] = st.slider(
                    "Rata-rata Poin (5 GW)", 0.0, 18.0, float(np.clip(base_row["pts_roll5"], 0.0, 18.0)), 0.2
                )
                features_input["mins_roll5"] = st.slider(
                    "Rata-rata Menit (5 GW)", 0.0, 120.0, float(np.clip(base_row["mins_roll5"], 0.0, 120.0)), 1.0
                )
            with a3:
                features_input["bps_roll3"] = st.slider(
                    "Rata-rata BPS (3 GW)", 0.0, 60.0, float(np.clip(base_row["bps_roll3"], 0.0, 60.0)), 0.5
                )
                features_input["xa_roll5"] = st.slider(
                    "Rata-rata xA (5 GW)", 0.0, 1.5, float(np.clip(base_row["xa_roll5"], 0.0, 1.5)), 0.05
                )
                features_input["xgc_roll5"] = st.slider(
                    "Rata-rata xGC Tim (5 GW)", 0.0, 4.0, float(np.clip(base_row["xgc_roll5"], 0.0, 4.0)), 0.05
                )
            with a4:
                features_input["selected"] = st.number_input(
                    "Kepemilikan (Selected)", min_value=0, max_value=12_000_000, value=int(base_row["selected"]), step=50_000
                )
                features_input["transfers_balance"] = st.number_input(
                    "Net Transfer (GW Terakhir)",
                    min_value=-2_000_000,
                    max_value=2_000_000,
                    value=int(base_row["transfers_balance"]),
                    step=10_000,
                )

    # Run real-time inference & SHAP
    result = bundle.predict_and_explain(features_input)

    # Player context banner
    pos_code = str(features_input["position"])
    fixture_txt = (
        f"GW {target_next_gw}: {base_row['next_fixture_label']}"
        if not what_if_mode
        else f"Skenario What-If · {'Kandang (H)' if features_input['next_was_home'] >= 0.5 else 'Tandang (A)'} · Kebobolan Lawan {features_input['next_opp_conceded_roll5']:.1f}"
    )
    actual_badge = ""
    if not what_if_mode:
        actual_pts = int(base_row["next_gw_points"])
        is_hr = actual_pts >= 6
        actual_badge = (
            f" · Hasil Aktual GW {target_next_gw}: "
            f"<strong style='color:{'#059669' if is_hr else '#4B5563'};'>{actual_pts} poin ({'High Return' if is_hr else 'Non-HR'})</strong>"
        )

    st.markdown(
        f"""
        <div class="player-banner">
            <div>
                <span class="pos-tag pos-{pos_code}">{pos_code}</span>
                <span class="player-name">{base_row['name']}</span>
                <div class="player-sub">{base_row['team']} · Harga £{float(features_input['value']):.1f}m · Kepemilikan {int(features_input['selected']):,}{actual_badge}</div>
            </div>
            <div class="fixture-chip">{fixture_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3 Side-by-Side Prediction Cards
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            render_pred_card(
                "Feedforward Neural Network (FNN)",
                result["prob_fnn"],
                result["thr_fnn"],
                result["pred_fnn"],
                subtitle="PyTorch MLP (128-64-32)",
            ),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            render_pred_card(
                "XGBoost",
                result["prob_xgb"],
                result["thr_xgb"],
                result["pred_xgb"],
                subtitle="Gradient Boosted Trees",
            ),
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            render_pred_card(
                "Soft-Voting Ensemble (FNN + XGB)",
                result["prob_ensemble"],
                result["thr_ensemble"],
                result["pred_ensemble"],
                featured=True,
                subtitle="Konsensus Rata-Rata",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    # SHAP Explanation (Left) + 5-GW Recent Form Chart (Right)
    col_shap, col_form = st.columns([1.45, 1.0])
    with col_shap:
        st.markdown('<div class="section-kicker">Explainable AI (Local SHAP — XGBoost)</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Faktor Utama di Balik Prediksi Pemain Ini</div>', unsafe_allow_html=True)
        st.plotly_chart(build_local_shap_chart(result["shap_df"], top_n=10), width="stretch", config={"displayModeBar": False})
        st.markdown(
            f'<div class="insight-box">{summarize_shap_text(result["shap_df"], result["prob_ensemble"], result["thr_ensemble"])}</div>',
            unsafe_allow_html=True,
        )

    with col_form:
        st.markdown('<div class="section-kicker">Konteks Performa Historis</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="section-heading">Tren Poin & Menit Bermain (s/d GW {selected_gw})</div>', unsafe_allow_html=True)
        st.plotly_chart(build_recent_form_chart(player_hist, selected_gw), width="stretch", config={"displayModeBar": False})

        with st.expander("Lihat ringkasan 18 fitur input yang dipakai model"):
            feat_rows = [
                {
                    "Fitur": FEATURE_LABELS_ID.get(k, k),
                    "Kode": k,
                    "Nilai": (
                        str(features_input[k])
                        if k == "position"
                        else f"{float(features_input[k]):,.2f}"
                    ),
                }
                for k in CORE_FEATURES
            ]
            st.dataframe(pd.DataFrame(feat_rows), hide_index=True, width="stretch", height=280)


# ===========================================================================
# TAB 2: FPL SCOUT — TOP RECOMMENDATIONS PER GAMEWEEK
# ===========================================================================
with tab_scout:
    st.markdown('<div class="section-kicker">Rekomendasi Berbasis Data · Test Set Musim 2025-26</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">FPL Scout — Peringkat Pemain Berpeluang High Return per Gameweek</div>', unsafe_allow_html=True)

    f1, f2, f3, f4, f5 = st.columns([1.0, 1.3, 1.1, 1.3, 0.9])
    all_next_gws = sorted(preds_df["next_gw"].unique().tolist())
    with f1:
        scout_gw = st.selectbox("Target Gameweek", options=all_next_gws, index=min(24, len(all_next_gws) - 1), format_func=lambda g: f"GW {int(g)}")
    with f2:
        rank_model = st.selectbox(
            "Urutkan Berdasarkan",
            options=["Ensemble (FNN + XGB)", "XGBoost", "FNN (PyTorch)"],
            index=0,
        )
    with f3:
        pos_filter = st.multiselect("Posisi", options=VALID_POSITIONS, default=VALID_POSITIONS)
    with f4:
        max_price = st.slider("Batas Harga Maksimal (£m)", min_value=4.0, max_value=15.5, value=15.5, step=0.5)
    with f5:
        top_k = st.selectbox("Tampilkan", options=[10, 15, 20, 30], index=0, format_func=lambda n: f"Top {n}")

    sort_col = {
        "Ensemble (FNN + XGB)": "prob_ensemble",
        "XGBoost": "prob_xgb",
        "FNN (PyTorch)": "prob_fnn",
    }[rank_model]

    gw_pool = preds_df[
        (preds_df["next_gw"] == scout_gw)
        & (preds_df["position"].isin(pos_filter if pos_filter else VALID_POSITIONS))
        & (preds_df["value"] <= max_price)
    ].copy()

    gw_top = gw_pool.sort_values(sort_col, ascending=False).head(top_k).reset_index(drop=True)
    gw_top.insert(0, "Peringkat", range(1, len(gw_top) + 1))

    # KPI Summary Strip
    if len(gw_top) > 0:
        hit_rate = float(gw_top["high_return_next_gw"].mean()) * 100.0
        avg_pts = float(gw_top["next_gw_points"].mean())
        base_gw_rate = float(gw_pool["high_return_next_gw"].mean()) * 100.0 if len(gw_pool) else 0.0
        top_pick = gw_top.iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(render_kpi_box(f"Hit Rate Aktual Top {top_k}", f"{hit_rate:.1f}%", f"vs rata-rata populasi GW {scout_gw}: {base_gw_rate:.1f}%"), unsafe_allow_html=True)
        with k2:
            st.markdown(render_kpi_box(f"Rata-rata Poin Top {top_k}", f"{avg_pts:.2f} pts", "Hasil aktual di Premier League 2025-26"), unsafe_allow_html=True)
        with k3:
            st.markdown(render_kpi_box("Rekomendasi #1", f"{top_pick[sort_col]*100:.1f}%", f"{top_pick['name']} ({top_pick['team']})"), unsafe_allow_html=True)
        with k4:
            st.markdown(render_kpi_box("Kandidat Tersaring", f"{len(gw_pool):,}", f"Harga <= £{max_price:.1f}m"), unsafe_allow_html=True)

        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

        # Scout table with ProgressColumn
        display_df = gw_top[
            [
                "Peringkat",
                "name",
                "team",
                "position",
                "value",
                "next_fixture_label",
                "prob_fnn",
                "prob_xgb",
                "prob_ensemble",
                "next_gw_points",
                "high_return_next_gw",
            ]
        ].copy()
        display_df["prob_fnn"] = display_df["prob_fnn"] * 100.0
        display_df["prob_xgb"] = display_df["prob_xgb"] * 100.0
        display_df["prob_ensemble"] = display_df["prob_ensemble"] * 100.0
        display_df["status_aktual"] = display_df["high_return_next_gw"].map({1: "High Return", 0: "Non-HR"})
        display_df = display_df.drop(columns=["high_return_next_gw"])

        st.dataframe(
            display_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Peringkat": st.column_config.NumberColumn("#", width="small"),
                "name": st.column_config.TextColumn("Pemain", width="medium"),
                "team": st.column_config.TextColumn("Klub", width="small"),
                "position": st.column_config.TextColumn("Pos", width="small"),
                "value": st.column_config.NumberColumn("Harga", format="£%.1fm", width="small"),
                "next_fixture_label": st.column_config.TextColumn(f"Jadwal GW {scout_gw}", width="medium"),
                "prob_fnn": st.column_config.ProgressColumn("FNN", format="%.1f%%", min_value=0.0, max_value=75.0),
                "prob_xgb": st.column_config.ProgressColumn("XGBoost", format="%.1f%%", min_value=0.0, max_value=75.0),
                "prob_ensemble": st.column_config.ProgressColumn("Ensemble", format="%.1f%%", min_value=0.0, max_value=75.0),
                "next_gw_points": st.column_config.NumberColumn("Poin Aktual", width="small"),
                "status_aktual": st.column_config.TextColumn("Aktual", width="small"),
            },
        )

        # Value vs Probability Scatter (Budget Gems Finder)
        st.markdown('<div class="section-kicker" style="margin-top:0.8rem;">Peta Nilai & Peluang (Value Gems)</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="section-heading">Harga Pemain vs Probabilitas High Return — GW {scout_gw} (Top 60 Kandidat)</div>', unsafe_allow_html=True)

        scatter_df = gw_pool.sort_values(sort_col, ascending=False).head(60).copy()
        scatter_df["prob_pct"] = scatter_df[sort_col] * 100.0
        pos_colors = {"GK": "#D97706", "DEF": "#2563EB", "MID": "#7C3AED", "FWD": "#DC2626"}

        fig_sc = go.Figure()
        for pos in VALID_POSITIONS:
            sub = scatter_df[scatter_df["position"] == pos]
            if len(sub) == 0:
                continue
            fig_sc.add_trace(
                go.Scatter(
                    x=sub["value"],
                    y=sub["prob_pct"],
                    mode="markers",
                    name=pos,
                    marker=dict(
                        size=10,
                        color=pos_colors[pos],
                        opacity=0.85,
                        line=dict(width=1, color="#FFFFFF"),
                    ),
                    customdata=np.stack(
                        [sub["name"], sub["team"], sub["next_fixture_label"], sub["next_gw_points"]],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                        "Harga: £%{x:.1f}m | Probabilitas: %{y:.1f}%<br>"
                        "Jadwal: %{customdata[2]} | Aktual: %{customdata[3]} pts<extra></extra>"
                    ),
                )
            )
        fig_sc.update_layout(
            height=380,
            margin=dict(l=10, r=15, t=12, b=36),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title="Harga Pemain (£m)", gridcolor="#ECEEF2"),
            yaxis=dict(title=f"Probabilitas High Return — {rank_model} (%)", gridcolor="#ECEEF2"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            font=dict(family="Plus Jakarta Sans, sans-serif"),
        )
        st.plotly_chart(fig_sc, width="stretch", config={"displayModeBar": False})
    else:
        st.warning("Tidak ada pemain yang memenuhi kombinasi filter saat ini.")


# ===========================================================================
# TAB 3: MODEL COMPARISON & EVALUATION
# ===========================================================================
with tab_eval:
    st.markdown('<div class="section-kicker">Evaluasi Out-of-Sample · Musim 2025-26 (N = 28.497 Baris)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Perbandingan Performa Feedforward Neural Network (FNN) vs XGBoost</div>', unsafe_allow_html=True)

    tm = metrics_summary["test_metrics"]
    vm = metrics_summary["validation_metrics"]

    # Highlight KPIs
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.markdown(render_kpi_box("ROC-AUC Terbaik", f"{tm['ensemble']['roc_auc']:.4f}", f"XGB {tm['xgboost']['roc_auc']:.4f} · FNN {tm['fnn']['roc_auc']:.4f}"), unsafe_allow_html=True)
    with e2:
        st.markdown(render_kpi_box("PR-AUC Terbaik", f"{tm['ensemble']['pr_auc']:.4f}", f"3.88x di atas baseline (0.0701)"), unsafe_allow_html=True)
    with e3:
        st.markdown(render_kpi_box("F1-Score Terbaik", f"{tm['ensemble']['f1_score']:.4f}", f"XGB {tm['xgboost']['f1_score']:.4f} · FNN {tm['fnn']['f1_score']:.4f}"), unsafe_allow_html=True)
    with e4:
        st.markdown(render_kpi_box("Top-10 Hit Rate / GW", f"{tm['ensemble']['precision_at_top10_gw']*100:.1f}%", f"Rata-rata {tm['ensemble']['avg_points_top10_gw']:.2f} poin/pemain"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    # Full Comparison Table
    comp_rows = []
    for key, label in [
        ("fnn", "Feedforward Neural Network (PyTorch FNN)"),
        ("xgboost", "XGBoost (Gradient Boosted Trees)"),
        ("ensemble", "Soft-Voting Ensemble (50% FNN + 50% XGB)"),
    ]:
        m = tm[key]
        comp_rows.append(
            {
                "Model": label,
                "Threshold": m["threshold"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-Score": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
                "PR-AUC": m["pr_auc"],
                "Brier Score": m["brier_score"],
                "Top-10 Hit/GW": f"{m['precision_at_top10_gw']*100:.1f}%",
                "Avg Pts Top-10": m["avg_points_top10_gw"],
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

    # Interactive ROC & PR Curves side-by-side
    y_true_test = preds_df["high_return_next_gw"].values
    c_roc, c_pr = st.columns(2)
    with c_roc:
        st.markdown('<div class="section-kicker" style="margin-top:0.5rem;">Kurva Diskriminasi</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">ROC Curve (Test Set 2025-26)</div>', unsafe_allow_html=True)
        fig_roc = go.Figure()
        for col_name, lbl, clr, dash in [
            ("prob_fnn", f"FNN (AUC = {tm['fnn']['roc_auc']:.4f})", "#2563EB", "solid"),
            ("prob_xgb", f"XGBoost (AUC = {tm['xgboost']['roc_auc']:.4f})", "#059669", "solid"),
            ("prob_ensemble", f"Ensemble (AUC = {tm['ensemble']['roc_auc']:.4f})", "#37003C", "dash"),
        ]:
            fpr, tpr, _ = roc_curve(y_true_test, preds_df[col_name].values)
            step = max(len(fpr) // 350, 1)
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr[::step],
                    y=tpr[::step],
                    mode="lines",
                    name=lbl,
                    line=dict(color=clr, width=2.2, dash=dash),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random (0.5000)",
                line=dict(color="#9CA3AF", width=1.2, dash="dot"),
            )
        )
        fig_roc.update_layout(
            height=360,
            margin=dict(l=10, r=10, t=10, b=36),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title="False Positive Rate", gridcolor="#ECEEF2"),
            yaxis=dict(title="True Positive Rate (Recall)", gridcolor="#ECEEF2"),
            legend=dict(x=0.48, y=0.06, bgcolor="rgba(255,255,255,0.85)", bordercolor="#E5E7EB", borderwidth=1),
            font=dict(family="Plus Jakarta Sans, sans-serif"),
        )
        st.plotly_chart(fig_roc, width="stretch", config={"displayModeBar": False})

    with c_pr:
        st.markdown('<div class="section-kicker" style="margin-top:0.5rem;">Kurva Kelas Imbalanced (7,01% Positif)</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Precision-Recall Curve (Test Set 2025-26)</div>', unsafe_allow_html=True)
        fig_pr = go.Figure()
        for col_name, lbl, clr, dash in [
            ("prob_fnn", f"FNN (PR-AUC = {tm['fnn']['pr_auc']:.4f})", "#2563EB", "solid"),
            ("prob_xgb", f"XGBoost (PR-AUC = {tm['xgboost']['pr_auc']:.4f})", "#059669", "solid"),
            ("prob_ensemble", f"Ensemble (PR-AUC = {tm['ensemble']['pr_auc']:.4f})", "#37003C", "dash"),
        ]:
            prec, rec, _ = precision_recall_curve(y_true_test, preds_df[col_name].values)
            step = max(len(prec) // 350, 1)
            fig_pr.add_trace(
                go.Scatter(
                    x=rec[::step],
                    y=prec[::step],
                    mode="lines",
                    name=lbl,
                    line=dict(color=clr, width=2.2, dash=dash),
                )
            )
        base_rate = float(y_true_test.mean())
        fig_pr.add_hline(y=base_rate, line_dash="dot", line_color="#9CA3AF", annotation_text=f"Baseline ({base_rate:.4f})", annotation_position="top right")
        fig_pr.update_layout(
            height=360,
            margin=dict(l=10, r=10, t=10, b=36),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title="Recall", gridcolor="#ECEEF2"),
            yaxis=dict(title="Precision", range=[0, 1.02], gridcolor="#ECEEF2"),
            legend=dict(x=0.46, y=0.95, bgcolor="rgba(255,255,255,0.85)", bordercolor="#E5E7EB", borderwidth=1),
            font=dict(family="Plus Jakarta Sans, sans-serif"),
        )
        st.plotly_chart(fig_pr, width="stretch", config={"displayModeBar": False})

    # Confusion Matrices & Global SHAP Importance
    col_cm, col_gshap = st.columns([1.05, 1.0])
    with col_cm:
        st.markdown('<div class="section-kicker">Detail Prediksi Biner</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Confusion Matrix — FNN vs XGBoost</div>', unsafe_allow_html=True)
        cm_img = FIGURES_DIR / "03_confusion_matrices.png"
        if cm_img.exists():
            st.image(str(cm_img), width="stretch")

        st.markdown('<div class="section-kicker" style="margin-top:0.8rem;">Kurva Konvergensi Deep Learning</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Learning Curve PyTorch FNN (Early Stopping)</div>', unsafe_allow_html=True)
        fnn_img = FIGURES_DIR / "02_fnn_training_curves.png"
        if fnn_img.exists():
            st.image(str(fnn_img), width="stretch")

    with col_gshap:
        st.markdown('<div class="section-kicker">Explainable AI Global (3.000 Sampel Test Set)</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Top 12 Fitur Paling Berpengaruh (Mean |SHAP|)</div>', unsafe_allow_html=True)
        g_df = pd.DataFrame(bundle.shap_global).head(12).iloc[::-1]
        fig_gs = go.Figure(
            go.Bar(
                x=g_df["mean_abs_shap"],
                y=g_df["label"],
                orientation="h",
                marker_color="#059669",
                text=[f"{v:.4f}" for v in g_df["mean_abs_shap"]],
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=11),
            )
        )
        fig_gs.update_layout(
            height=380,
            margin=dict(l=10, r=55, t=8, b=32),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title="Mean |SHAP value|", range=[0, float(g_df["mean_abs_shap"].max()) * 1.18], gridcolor="#ECEEF2"),
            yaxis=dict(tickfont=dict(size=11.5)),
            font=dict(family="Plus Jakarta Sans, sans-serif"),
        )
        st.plotly_chart(fig_gs, width="stretch", config={"displayModeBar": False})

        with st.expander("Tampilkan Global SHAP Beeswarm Plot (arah pengaruh fitur)"):
            beeswarm_img = FIGURES_DIR / "06_shap_summary_beeswarm.png"
            if beeswarm_img.exists():
                st.image(str(beeswarm_img), width="stretch")

    # Analytical Synthesis
    st.markdown(
        f"""
        <div class="editorial-card" style="margin-top:0.5rem;">
            <div class="section-kicker">Ringkasan Analisis Model</div>
            <div class="section-heading">Interpretasi Perbandingan FNN vs XGBoost vs Ensemble</div>
            <ul style="margin:0; padding-left:1.25rem; font-size:0.9rem; line-height:1.65; color:#1F2937;">
                <li><strong>Generalisasi lintas musim tanpa overfitting:</strong> Selisih ROC-AUC antara Validation Set akhir 2024-25 (XGBoost <code>{vm['xgboost']['roc_auc']:.4f}</code>, FNN <code>{vm['fnn']['roc_auc']:.4f}</code>) dan Test Set musim baru 2025-26 (XGBoost <code>{tm['xgboost']['roc_auc']:.4f}</code>, FNN <code>{tm['fnn']['roc_auc']:.4f}</code>) hanya sekitar 0,002–0,003.</li>
                <li><strong>XGBoost unggul pada F1-Score &amp; Recall:</strong> XGBoost mencapai F1-Score <code>{tm['xgboost']['f1_score']:.4f}</code> (Recall <code>{tm['xgboost']['recall']*100:.1f}%</code>) dan PR-AUC <code>{tm['xgboost']['pr_auc']:.4f}</code>, karena pohon keputusan efektif memodelkan interaksi ambang batas pada fitur tabular (misal menit bermain &ge; 60 menit dikombinasikan dengan xG tinggi).</li>
                <li><strong>FNN (PyTorch) unggul pada Accuracy &amp; Top-10 Hit Rate tunggal:</strong> Dengan arsitektur <code>128-64-32</code> + BatchNorm + Dropout 0,25 + pembobotan kelas <code>pos_weight=13.04</code> yang dikalibrasi ulang (<em>prior-shift calibration</em>), FNN meraih Accuracy tertinggi (<code>{tm['fnn']['accuracy']*100:.2f}%</code>) serta Precision@Top-10/GW <code>{tm['fnn']['precision_at_top10_gw']*100:.1f}%</code>.</li>
                <li><strong>Soft-Voting Ensemble menjadi model paling seimbang:</strong> Menggabungkan probabilitas terkalibrasi kedua arsitektur berbeda ini menghasilkan skor tertinggi di <strong>F1-Score ({tm['ensemble']['f1_score']:.4f})</strong>, <strong>ROC-AUC ({tm['ensemble']['roc_auc']:.4f})</strong>, <strong>PR-AUC ({tm['ensemble']['pr_auc']:.4f})</strong>, <strong>Brier Score ({tm['ensemble']['brier_score']:.4f})</strong>, dan <strong>Top-10 Hit Rate ({tm['ensemble']['precision_at_top10_gw']*100:.1f}% · rata-rata {tm['ensemble']['avg_points_top10_gw']:.2f} poin/pemain)</strong>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Lihat log lengkap Hyperparameter Tuning (Validation Set 2024-25 GW 29-37)"):
        tc1, tc2 = st.columns(2)
        with tc1:
            st.markdown("**XGBoost Tuning Trials (6 konfigurasi)**")
            st.dataframe(pd.DataFrame(metrics_summary["tuning_logs"]["xgboost"]), hide_index=True, width="stretch")
        with tc2:
            st.markdown("**PyTorch FNN Tuning Trials (5 konfigurasi)**")
            st.dataframe(pd.DataFrame(metrics_summary["tuning_logs"]["fnn"]), hide_index=True, width="stretch")


# ===========================================================================
# TAB 4: METHODOLOGY, CULTURE THEME & DATASET AUDIT
# ===========================================================================
with tab_about:
    a_left, a_right = st.columns([1.15, 1.0])
    with a_left:
        st.markdown(
            """
            <div class="editorial-card">
                <div class="section-kicker">Tema Culture · Global Pop & Digital Sports Culture</div>
                <div class="section-heading">Latar Belakang & Relevansi Proyek</div>
                <p style="font-size:0.9rem; line-height:1.65; color:#1F2937;">
                    Sepak bola Premier League telah berkembang menjadi salah satu fenomena budaya populer global yang melahirkan ekosistem <strong>budaya olahraga digital (<em>digital sports culture</em>)</strong> melalui <strong>Fantasy Premier League (FPL)</strong> dengan lebih dari 10 juta manajer aktif di seluruh dunia, termasuk komunitas besar di Indonesia.
                </p>
                <p style="font-size:0.9rem; line-height:1.65; color:#1F2937; margin-bottom:0;">
                    Proyek ini menerapkan pendekatan berbasis data untuk membantu pengambilan keputusan mingguan manajer FPL dengan memprediksi peluang seorang pemain mencetak <strong>High Return (&ge; 6 poin)</strong> pada Gameweek berikutnya, lengkap dengan transparansi alasan prediksi melalui <strong>Explainable AI (SHAP)</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="editorial-card">
                <div class="section-kicker">Pencegahan Data Leakage & Time-Based Split</div>
                <div class="section-heading">Desain Pipeline Data Multi-Musim</div>
                <ul style="font-size:0.89rem; line-height:1.65; color:#1F2937; margin-bottom:0; padding-left:1.2rem;">
                    <li><strong>Pembersihan Data:</strong> Menghapus 322 baris non-pemain (<code>position == 'AM'</code>, chip <em>Assistant Manager</em> musim 2024-25), menormalisasi ID kanonik <code>element</code>, dan mengagregasi <em>Double Gameweek</em> per <code>(season, element, GW)</code>.</li>
                    <li><strong>18 Fitur Inti Bebas Leakage:</strong> Seluruh statistik performa (rata-rata 3 &amp; 5 GW poin, menit, rasio starter, xG, xA, xGI, xGC, BPS, ICT, poin GW terakhir, net transfer, harga, kepemilikan) hanya diambil sampai <code>GW &le; t</code>. Dari <code>GW t+1</code> hanya dipakai info jadwal yang sudah diketahui sebelum kickoff (kandang/tandang dan rata-rata kebobolan lawan pada 5 laga sebelum <code>GW t+1</code>).</li>
                    <li><strong>Pembagian Kronologis:</strong> <em>Train</em> = <code>2023-24</code> penuh + <code>2024-25</code> GW 1–28 (47.317 baris), <em>Validation</em> = <code>2024-25</code> GW 29–37 (6.695 baris), <em>Test</em> = seluruh musim <code>2025-26</code> (28.497 baris).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with a_right:
        st.markdown(
            """
            <div class="editorial-card">
                <div class="section-kicker">Identitas & Sumber Dataset</div>
                <div class="section-heading">Informasi Proyek UAP</div>
                <table style="width:100%; font-size:0.88rem; border-collapse:collapse;">
                    <tr><td style="padding:0.35rem 0; color:#6B7280; width:38%;">Penyusun</td><td style="padding:0.35rem 0; font-weight:600;">Muchammad Rifqi Dzaki Arrafi</td></tr>
                    <tr><td style="padding:0.35rem 0; color:#6B7280;">NIM / Kelas</td><td style="padding:0.35rem 0; font-weight:600;">202310370311441 · Machine Learning 7C</td></tr>
                    <tr><td style="padding:0.35rem 0; color:#6B7280;">Institusi</td><td style="padding:0.35rem 0;">Laboratorium Informatika, UMM</td></tr>
                    <tr><td style="padding:0.35rem 0; color:#6B7280;">Sumber Dataset</td><td style="padding:0.35rem 0;"><a href="https://github.com/vaastav/Fantasy-Premier-League" target="_blank">vaastav/Fantasy-Premier-League</a> (2023-24 s/d 2025-26)</td></tr>
                    <tr><td style="padding:0.35rem 0; color:#6B7280;">Ukuran Dataset</td><td style="padding:0.35rem 0; font-weight:600;">87.087 baris mentah &rarr; 82.509 berlabel · 42 kolom asli (18 fitur inti)</td></tr>
                    <tr><td style="padding:0.35rem 0; color:#6B7280;">Repositori GitHub</td><td style="padding:0.35rem 0;"><a href="https://github.com/rifqidzaki/UAP-ML-FPL-High-Return" target="_blank">rifqidzaki/UAP-ML-FPL-High-Return</a></td></tr>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

        eda_img = FIGURES_DIR / "01_target_distribution_and_positions.png"
        if eda_img.exists():
            st.markdown('<div class="section-kicker">Distribusi Target & Posisi (3 Musim)</div>', unsafe_allow_html=True)
            st.image(str(eda_img), width="stretch")
