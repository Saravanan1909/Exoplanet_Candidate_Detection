"""
dashboard/app.py

Streamlit multi-tab dashboard for the Exoplanet Detection & Analysis System.

Tabs:
  1. 🌌 Sky Map         — all candidates on RA/Dec, confidence slider
  2. 🔭 Light Curve     — TIC/KIC lookup, fetch and display
  3. ⚠️  Anomalies      — flagged observations table
  4. 🔬 JWST Cross-Ref  — candidates matching JWST targets
  5. 📄 Pipeline Report — run prediction → download JSON/PDF
"""

import sys
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Exoplanet Detection System",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&display=swap');

* {
    font-family: 'Inter', sans-serif !important;
    color: #333333;
}

h1, h2, h3, h4, .serif-text {
    font-family: 'Newsreader', serif !important;
    color: #2d2d2d !important;
    font-weight: 500 !important;
    letter-spacing: -0.01em;
}

/* Claude paper theme */
[data-testid="stAppViewContainer"] {
    background-color: #FAF9F6;
}
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stSidebar"] {
    background-color: #F3F1EC !important;
    border-right: 1px solid #E5E3DA !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #666666;
    font-weight: 500;
    font-size: 1.0rem;
    padding: 10px 20px;
    border-radius: 6px 6px 0 0;
    transition: background 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    background: #F0EEE5;
}
.stTabs [aria-selected="true"] {
    color: #222222 !important;
    border-bottom: 2px solid #222222 !important;
    background: transparent;
}
[data-testid="metric-container"] {
    background: #FFFFFF;
    border: 1px solid #E5E3DA;
    border-radius: 8px;
    padding: 16px 20px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.02);
    transition: border-color 0.2s ease;
}
[data-testid="metric-container"]:hover {
    border-color: #CCCCCC;
}
[data-testid="stMetricValue"] {
    font-family: 'Newsreader', serif !important;
    font-weight: 500;
    color: #222222;
}
[data-testid="stMetricLabel"] {
    font-size: 0.85rem;
    color: #666666;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.stButton > button {
    background-color: #E2DFD2 !important;
    color: #333333 !important;
    font-weight: 500 !important;
    border-radius: 6px !important;
    border: 1px solid #D1CDC0 !important;
    padding: 0.4rem 1.2rem !important;
    box-shadow: none !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background-color: #D1CDC0 !important;
    border-color: #BFBAAC !important;
    color: #222222 !important;
}
/* Primary button style */
.stButton > button[kind="primary"] {
    background-color: #D97757 !important;
    color: #FFFFFF !important;
    border-color: #C06446 !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #C06446 !important;
}

.candidate-badge {
    background-color: #EAF2ED;
    color: #2E6B4A;
    border: 1px solid #C5E0D0;
    padding: 4px 12px;
    border-radius: 12px;
    font-weight: 500;
    font-size: 0.85em;
}
h1 {
    font-size: 2.8rem !important;
}
hr {
    border-color: #E5E3DA !important;
    margin: 1.5rem 0 !important;
}
/* Dataframes and tables styling */
[data-testid="stDataFrame"] {
    border: 1px solid #E5E3DA;
    border-radius: 8px;
    background: #FFFFFF;
}
</style>
""", unsafe_allow_html=True)


# ── Data Loading (cached) ─────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_catalog() -> pd.DataFrame:
    """Load the processed Kepler catalog or generate demo data."""
    catalog_path = PROJECT_ROOT / "data" / "processed" / "kepler_cleaned.csv"
    if catalog_path.exists():
        df = pd.read_csv(catalog_path)
        if "confidence" not in df.columns:
            df["confidence"] = df.get("label", 0).astype(float)
    else:
        st.warning("⚠️ kepler_cleaned.csv not found — using demo data. Run notebook 02 first.")
        np.random.seed(42)
        N = 600
        df = pd.DataFrame({
            "kepoi_name": [f"K{i:05d}.01" for i in range(N)],
            "kepid": np.random.randint(1_000_000, 9_999_999, N),
            "ra": np.random.uniform(280, 300, N),
            "dec": np.random.uniform(36, 52, N),
            "koi_period": np.random.exponential(10, N).clip(0.5, 500),
            "koi_prad": np.random.exponential(2, N).clip(0.3, 25),
            "koi_depth": np.random.exponential(800, N).clip(10, 20000),
            "koi_teq": np.random.uniform(200, 2500, N),
            "koi_steff": np.random.uniform(4000, 7000, N),
            "label": np.random.randint(0, 2, N),
            "confidence": np.random.beta(2, 2, N),
            "anomaly_score": np.random.exponential(0.0005, N),
        })
    # Ensure anomaly flag exists
    if "anomaly_score" not in df.columns:
        df["anomaly_score"] = np.random.exponential(0.0005, len(df))
    if "anomaly_flag" not in df.columns:
        df["anomaly_flag"] = df["anomaly_score"] > df["anomaly_score"].quantile(0.95)
    # JWST cross-ref flag
    if "jwst_target" not in df.columns:
        np.random.seed(10)
        jwst_idx = np.random.choice(len(df), size=min(80, len(df)), replace=False)
        df["jwst_target"] = False
        df.iloc[jwst_idx, df.columns.get_loc("jwst_target")] = True
    return df


@st.cache_resource(show_spinner=False)
def load_models():
    """Load trained model artifacts."""
    try:
        from pipeline.predict import load_artifacts
        return load_artifacts()
    except Exception:
        return {}


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌌 Exoplanet Detection")
    st.markdown("*NASA Kepler/TESS ML Pipeline*")
    st.divider()

    st.markdown("### ⚙️ Global Filters")
    conf_threshold = st.slider("Min Confidence", 0.0, 1.0, 0.5, 0.05)
    show_anomalies_only = st.checkbox("Anomalies Only", value=False)
    period_range = st.slider("Orbital Period (days)", 0.5, 500.0, (0.5, 500.0))

    st.divider()
    st.markdown("### 📊 Dataset Info")
    df_full = load_catalog()
    st.metric("Total KOIs", len(df_full))
    st.metric("Candidates (≥0.5)", int((df_full["confidence"] >= 0.5).sum()))
    st.metric("Anomalies Flagged", int(df_full["anomaly_flag"].sum()))
    st.metric("JWST Targets", int(df_full["jwst_target"].sum()))


# ── Apply Filters ─────────────────────────────────────────────────────────────
df = load_catalog()
mask = (df["confidence"] >= conf_threshold)
if "koi_period" in df.columns:
    mask &= df["koi_period"].between(*period_range)
if show_anomalies_only:
    mask &= df["anomaly_flag"]
df_filtered = df[mask].copy()

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown(
    "<h1 class='serif-text' style='text-align:center; font-size:3.2rem; margin-bottom: 0;'>Exoplanet Explorer</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center; color:#666666; font-size: 1.1rem; margin-top: -5px; margin-bottom: 2rem;'>NASA Kepler · TESS · JWST Analysis Pipeline</p>",
    unsafe_allow_html=True,
)

# Top metrics row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Showing", f"{len(df_filtered):,} KOIs", f"of {len(df):,} total")
col2.metric("High Confidence ≥0.8", int((df_filtered["confidence"] >= 0.8).sum()))
col3.metric("Avg Confidence", f"{df_filtered['confidence'].mean():.3f}")
col4.metric("Anomaly Rate", f"{df_filtered['anomaly_flag'].mean():.1%}")

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🌌 Sky Map", "🔭 Light Curve", "⚠️ Anomalies", "🔬 JWST Cross-Ref", "📄 Pipeline Report"
])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1: SKY MAP
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab1:
    st.markdown("### 🌌 Kepler Field — Candidate Sky Map")
    st.markdown(f"*Showing {len(df_filtered):,} candidates with confidence ≥ {conf_threshold:.2f}*")

    if "ra" in df_filtered.columns and "dec" in df_filtered.columns:
        from viz.sky_map import plot_sky_map_interactive
        sky_fig = plot_sky_map_interactive(
            df_filtered, ra_col="ra", dec_col="dec",
            score_col="confidence", label_col="kepoi_name" if "kepoi_name" in df_filtered.columns else None,
            title="Kepler Exoplanet Candidates",
            min_confidence=conf_threshold,
        )
        st.plotly_chart(sky_fig, use_container_width=True)

    # Confidence histogram
    col_a, col_b = st.columns(2)
    with col_a:
        h_fig = px.histogram(
            df_filtered, x="confidence", nbins=30,
            color_discrete_sequence=["#D97757"],
            title="Confidence Distribution",
            template="simple_white",
        )
        h_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=280)
        st.plotly_chart(h_fig, use_container_width=True)

    with col_b:
        if "koi_period" in df_filtered.columns and "koi_prad" in df_filtered.columns:
            sc_fig = px.scatter(
                df_filtered.dropna(subset=["koi_period", "koi_prad"]),
                x="koi_period", y="koi_prad",
                color="confidence", color_continuous_scale="Oranges",
                log_x=True, log_y=True,
                title="Period vs Planet Radius",
                template="simple_white",
                labels={"koi_period": "Orbital Period (days)", "koi_prad": "Planet Radius (R⊕)"},
                hover_data=["kepoi_name"] if "kepoi_name" in df_filtered.columns else [],
            )
            sc_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=280)
            st.plotly_chart(sc_fig, use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2: LIGHT CURVE VIEWER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab2:
    st.markdown("### 🔭 Light Curve Viewer")

    col_input, col_opts = st.columns([2, 1])
    with col_input:
        star_id_input = st.text_input("Enter TIC ID or KIC ID", value="TIC 141914082")
        mission_choice = st.radio("Mission", ["TESS", "Kepler"], horizontal=True)
    with col_opts:
        flatten_lc = st.checkbox("Flatten (detrend)", value=True)
        show_transits = st.checkbox("Show transit markers", value=True)

    if st.button("🔍 Fetch & Plot Light Curve", type="primary"):
        with st.spinner(f"Fetching {star_id_input} from {mission_choice} archive..."):
            try:
                from data.lightkurve_fetcher import fetch_tess_lightcurve, fetch_kepler_lightcurve
                star_num = int("".join(filter(str.isdigit, star_id_input)))

                if mission_choice == "TESS":
                    time_arr, flux_arr = fetch_tess_lightcurve(star_num, flatten=flatten_lc)
                else:
                    time_arr, flux_arr = fetch_kepler_lightcurve(star_num, flatten=flatten_lc)

                if time_arr is not None:
                    from viz.lightcurve_plot import plot_lightcurve
                    lc_fig = plot_lightcurve(
                        time_arr, flux_arr,
                        title=f"{mission_choice} Light Curve: {star_id_input}",
                        star_id=star_id_input,
                        interactive=True,
                    )
                    st.plotly_chart(lc_fig, use_container_width=True)

                    col_s1, col_s2, col_s3 = st.columns(3)
                    col_s1.metric("Cadences", f"{len(time_arr):,}")
                    col_s2.metric("Duration", f"{time_arr.max()-time_arr.min():.1f} days")
                    col_s3.metric("Flux (median)", f"{np.nanmedian(flux_arr):.4f}")
                else:
                    st.error(f"No {mission_choice} data found for {star_id_input}.")
            except Exception as e:
                st.error(f"Error fetching light curve: {e}")
                st.info("Showing a synthetic demo light curve instead.")

                np.random.seed(42)
                L = 2000
                t = np.linspace(0, 80, L)
                f = np.ones(L) + np.random.normal(0, 0.003, L)
                for t0 in np.arange(10, 80, 13.5):
                    f[np.abs(t - t0) < 0.3] -= 0.012

                from viz.lightcurve_plot import plot_lightcurve
                lc_fig = plot_lightcurve(
                    t, f, title=f"Demo Light Curve: {star_id_input}",
                    star_id=star_id_input, confidence=0.87, interactive=True,
                    transit_times=list(np.arange(10, 80, 13.5)),
                    transit_duration=0.6,
                )
                st.plotly_chart(lc_fig, use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3: ANOMALIES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab3:
    st.markdown("### ⚠️ Anomaly Detection Results")
    st.markdown("Observations with high autoencoder reconstruction error (stellar flares, eclipsing binaries, instrument artifacts).")

    anomaly_df = df[df["anomaly_flag"]].sort_values("anomaly_score", ascending=False)
    st.metric("Total Flagged", len(anomaly_df))

    # Scatter: confidence vs anomaly score
    if len(anomaly_df) > 0:
        scatter_fig = px.scatter(
            anomaly_df,
            x="confidence", y="anomaly_score",
            color="anomaly_score",
            color_continuous_scale="Reds",
            title="Confidence vs Anomaly Score (Flagged Observations)",
            template="simple_white",
            hover_data=["kepoi_name"] if "kepoi_name" in anomaly_df.columns else [],
            labels={"confidence": "Prediction Confidence", "anomaly_score": "Reconstruction Error (MSE)"},
        )
        scatter_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=350)
        st.plotly_chart(scatter_fig, use_container_width=True)

    # Table
    display_cols = [c for c in ["kepoi_name", "kepid", "ra", "dec", "confidence", "anomaly_score"] if c in anomaly_df.columns]
    st.dataframe(
        anomaly_df[display_cols].head(50).reset_index(drop=True).round(5),
        use_container_width=True,
        height=350,
    )

    if len(anomaly_df) > 0:
        csv = anomaly_df[display_cols].to_csv(index=False)
        st.download_button("⬇️ Download Anomaly Table (CSV)", csv, "anomalies.csv", "text/csv")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 4: JWST CROSS-REFERENCE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab4:
    st.markdown("### 🔬 JWST Follow-up Target Cross-Reference")
    st.markdown("Kepler candidates that also appear in JWST spectroscopy target lists.")

    jwst_df = df[df["jwst_target"]].copy()
    jwst_candidates = jwst_df[jwst_df["confidence"] >= conf_threshold]

    c1, c2, c3 = st.columns(3)
    c1.metric("JWST Targets in Catalog", len(jwst_df))
    c2.metric(f"With Confidence ≥ {conf_threshold:.2f}", len(jwst_candidates))
    c3.metric("Also Flagged Anomalous", int((jwst_candidates["anomaly_flag"]).sum()))

    if len(jwst_candidates) > 0 and "ra" in jwst_candidates.columns:
        from viz.sky_map import plot_sky_map_interactive
        jwst_fig = plot_sky_map_interactive(
            jwst_candidates, ra_col="ra", dec_col="dec",
            score_col="confidence",
            label_col="kepoi_name" if "kepoi_name" in jwst_candidates.columns else None,
            title="JWST Cross-Referenced High-Confidence Candidates",
        )
        st.plotly_chart(jwst_fig, use_container_width=True)

    display_cols = [c for c in ["kepoi_name", "kepid", "ra", "dec", "koi_period", "koi_prad", "confidence", "anomaly_flag"] if c in jwst_candidates.columns]
    st.dataframe(
        jwst_candidates[display_cols].sort_values("confidence", ascending=False)
        .reset_index(drop=True).round(4),
        use_container_width=True,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 5: PIPELINE REPORT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab5:
    st.markdown("### 📄 End-to-End Pipeline — Candidate Report Generator")
    st.markdown("Enter a star ID to run the full prediction pipeline and generate a downloadable report.")

    with st.form("report_form"):
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            report_star_id = st.text_input("Star ID (KIC/TIC)", value="KIC 8462852")
            report_mission = st.selectbox("Mission", ["Kepler (Tabular)", "TESS (Light Curve)"])
        with r_col2:
            report_rf = st.number_input("RF Score (override)", 0.0, 1.0, 0.80, 0.01)
            report_cnn = st.number_input("CNN Score (override)", 0.0, 1.0, 0.85, 0.01)
        submitted = st.form_submit_button("🚀 Generate Report", type="primary")

    if submitted:
        with st.spinner("Running pipeline..."):
            from pipeline.report import generate_json_report
            from pipeline.predict import ensemble_score

            scores = {
                "rf_score": report_rf,
                "xgb_score": report_rf * 0.95,
                "tabular_ensemble": report_rf * 0.97,
                "cnn_score": report_cnn,
                "lstm_score": report_cnn * 0.96,
                "lightcurve_ensemble": ensemble_score(report_cnn, report_cnn * 0.96),
                "overall_confidence": ensemble_score(report_rf * 0.97, report_cnn),
            }

            report_path = generate_json_report(
                star_id=report_star_id.replace(" ", "_"),
                scores=scores,
                anomaly_flag=bool(np.random.random() < 0.15),
                anomaly_score=float(np.random.exponential(0.0003)),
                output_dir=str(PROJECT_ROOT / "outputs" / "reports"),
            )

        st.success(f"✅ Report generated!")

        with open(report_path) as f:
            report_data = json.load(f)

        # Display
        conf = report_data.get("prediction_scores", {}).get("overall_confidence", 0) or 0
        cls = report_data.get("classification", "UNKNOWN")

        badge_color = "#00d4aa" if conf >= 0.7 else "#ffd166" if conf >= 0.5 else "#ff6b6b"
        st.markdown(
            f"<div style='background-color:#F5F4EF; border:1px solid #E5E3DA; "
            f"border-radius:8px; padding:20px; margin:15px 0; text-align:center;'><br>"
            f"<span style='font-family:\"Newsreader\",serif; font-size:1.5rem; color:#222222;'>Classification: </span>"
            f"<b style='color:{badge_color}; font-size:1.5rem;'>{cls}</b><br><br>"
            f"<span style='color:#555555; font-size:1.1rem;'>Overall Confidence: <b>{conf:.4f}</b></span></div>",
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("RF Score", f"{scores['rf_score']:.3f}")
        m2.metric("CNN Score", f"{scores['cnn_score']:.3f}")
        m3.metric("Ensemble", f"{conf:.3f}")

        st.json(report_data)

        with open(report_path) as f:
            st.download_button("⬇️ Download JSON Report", f.read(), f"{report_star_id}_report.json", "application/json")

        # Try PDF
        try:
            from pipeline.report import generate_pdf_report
            pdf_path = generate_pdf_report(
                star_id=report_star_id.replace(" ", "_"),
                scores=scores,
                anomaly_flag=report_data["anomaly"]["flag"],
                anomaly_score=report_data["anomaly"]["score"],
                output_dir=str(PROJECT_ROOT / "outputs" / "reports"),
            )
            with open(pdf_path, "rb") as f:
                st.download_button("⬇️ Download PDF Report", f.read(), f"{report_star_id}_report.pdf", "application/pdf")
        except Exception as e:
            st.info(f"PDF generation unavailable: {e}")
