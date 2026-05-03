"""
Page 4 · Adaptive Comfort Model (ASHRAE 55)
Neutral temperature regression, outdoor temperature vs. neutral temperature.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.data_loader import load_merged, load_metadata
from utils.thermal_comfort import compute_neutral_temp
from utils.visualization import adaptive_comfort_plot

st.set_page_config(page_title="Adaptive Comfort", page_icon="🏔️", layout="wide")
st.title("🏔️ Adaptive Comfort Model")
st.caption("ASHRAE 55 Adaptive Model · Neutral Temperature Analysis")

with st.spinner("Loading…"):
    df = load_merged()
    meta = load_metadata()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Options")
    min_records = st.slider("Min records per building", 5, 50, 10)
    t_out_range = st.slider("Outdoor temp range (°C)", -5.0, 45.0, (10.0, 33.0))
    neutral_range = st.slider("Neutral temp range (°C)", 10.0, 40.0, (17.0, 32.0))
    bt_filter = st.multiselect(
        "Building type",
        options=sorted(df["building_type"].dropna().unique()) if "building_type" in df.columns else [],
        default=["office"] if "office" in df.get("building_type", pd.Series()).values else [],
    )

# ── Data preparation ──────────────────────────────────────────────────────────
required = ["ta", "thermal_sensation", "t_out_isd", "t_out"]
valid_mask = (
    df["ta"].notna() &
    df["thermal_sensation"].notna() &
    (df["t_out_isd"].notna() | df["t_out"].notna())
)
df_acm = df[valid_mask].copy()
df_acm["t_out_combined"] = df_acm["t_out_isd"].fillna(df_acm["t_out"])

if bt_filter and "building_type" in df_acm.columns:
    df_acm = df_acm[df_acm["building_type"].isin(bt_filter)]

n_records = len(df_acm)
n_buildings = df_acm["building_id"].nunique() if "building_id" in df_acm.columns else 0
st.info(f"**{n_records:,}** records in **{n_buildings:,}** buildings qualify for adaptive analysis")

# ── Compute neutral temperatures ──────────────────────────────────────────────
with st.spinner("Computing neutral temperatures per building (OLS regression)…"):
    rows = []
    for bldg_id, grp in df_acm.groupby("building_id"):
        n = compute_neutral_temp(grp)
        if n is not None and neutral_range[0] <= n <= neutral_range[1]:
            t_out_mean = grp["t_out_combined"].mean()
            if t_out_range[0] <= t_out_mean <= t_out_range[1]:
                ct = grp["cooling_type"].mode().iloc[0] if "cooling_type" in grp.columns and len(grp["cooling_type"].dropna()) else "Unknown"
                region = grp["region"].mode().iloc[0] if "region" in grp.columns and len(grp["region"].dropna()) else "Unknown"
                rows.append({
                    "building_id": bldg_id,
                    "neutral_temp": n,
                    "t_out_mean": t_out_mean,
                    "cooling_type": ct,
                    "region": region,
                    "records": len(grp),
                })
    df_models = pd.DataFrame(rows)
    df_models = df_models[df_models["records"] >= min_records]

st.success(f"✅ Computed neutral temperatures for **{len(df_models)}** buildings")

# ── KPIs ─────────────────────────────────────────────────────────────────────
if not df_models.empty:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Buildings analysed", len(df_models))
    c2.metric("Mean Neutral Temp (°C)", f"{df_models['neutral_temp'].mean():.1f}")
    c3.metric("Min Neutral Temp (°C)",  f"{df_models['neutral_temp'].min():.1f}")
    c4.metric("Max Neutral Temp (°C)",  f"{df_models['neutral_temp'].max():.1f}")

tabs = st.tabs([
    "🔵 ACM Scatter", "📊 Distributions", "📋 Building Table",
    "🌍 By Region", "📐 ASHRAE 55 Limits",
])

# ── Tab 1: Main scatter ───────────────────────────────────────────────────────
with tabs[0]:
    st.subheader("Neutral Temperature vs. Mean Outdoor Temperature")
    st.markdown(
        """
        Each point represents one building. Size ∝ number of records.
        Regression lines are **weighted least squares** (weight = record count),
        following the methodology of the official `example_acm.py` script.
        """
    )
    if not df_models.empty:
        st.plotly_chart(adaptive_comfort_plot(df_models), use_container_width=True)

# ── Tab 2: Distributions ──────────────────────────────────────────────────────
with tabs[1]:
    if not df_models.empty:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                px.histogram(df_models, x="neutral_temp", color="cooling_type",
                              nbins=30, template="plotly_dark", barmode="overlay",
                              title="Neutral Temperature Distribution"),
                use_container_width=True,
            )
        with col2:
            st.plotly_chart(
                px.histogram(df_models, x="t_out_mean", color="cooling_type",
                              nbins=30, template="plotly_dark", barmode="overlay",
                              title="Mean Outdoor Temperature Distribution"),
                use_container_width=True,
            )

# ── Tab 3: Table ──────────────────────────────────────────────────────────────
with tabs[2]:
    if not df_models.empty:
        st.dataframe(df_models.sort_values("neutral_temp"), use_container_width=True)
        csv = df_models.to_csv(index=False).encode()
        st.download_button("⬇️ Download neutral temp table", csv, "neutral_temps.csv")

# ── Tab 4: Region ─────────────────────────────────────────────────────────────
with tabs[3]:
    if not df_models.empty and "region" in df_models.columns:
        region_summary = df_models.groupby("region").agg(
            n_buildings=("building_id", "count"),
            mean_neutral=("neutral_temp", "mean"),
            std_neutral=("neutral_temp", "std"),
            mean_t_out=("t_out_mean", "mean"),
        ).reset_index().round(2)
        st.dataframe(region_summary, use_container_width=True)
        st.plotly_chart(
            px.bar(region_summary, x="region", y="mean_neutral", error_y="std_neutral",
                   title="Mean Neutral Temperature by Region",
                   template="plotly_dark", color="region"),
            use_container_width=True,
        )

# ── Tab 5: ASHRAE 55 limits ───────────────────────────────────────────────────
with tabs[4]:
    st.subheader("ASHRAE 55 — 2021 Adaptive Comfort Model Limits")
    st.markdown(
        """
        The ASHRAE 55-2021 adaptive comfort model defines acceptable operative temperature
        ranges as a function of the prevailing mean outdoor temperature:

        - **80% acceptability**: $T_{comf} \\pm 3.5°C$
        - **90% acceptability**: $T_{comf} \\pm 2.5°C$

        where the neutral temperature:
        $$T_{comf} = 0.31 \\cdot T_{pma(out)} + 17.8$$
        """
    )
    t_out_arr = np.linspace(10, 33, 100)
    t_comf = 0.31 * t_out_arr + 17.8
    import plotly.graph_objects as go
    fig_ashrae = go.Figure()
    fig_ashrae.add_trace(go.Scatter(x=t_out_arr, y=t_comf, name="Neutral Temp", line=dict(color="white", width=2)))
    fig_ashrae.add_trace(go.Scatter(x=t_out_arr, y=t_comf + 3.5, name="80% upper", line=dict(color="#4CAF50", dash="dash")))
    fig_ashrae.add_trace(go.Scatter(x=t_out_arr, y=t_comf - 3.5, name="80% lower", line=dict(color="#4CAF50", dash="dash"),
                                     fill="tonexty", fillcolor="rgba(76,175,80,0.1)"))
    fig_ashrae.add_trace(go.Scatter(x=t_out_arr, y=t_comf + 2.5, name="90% upper", line=dict(color="#2196F3", dash="dot")))
    fig_ashrae.add_trace(go.Scatter(x=t_out_arr, y=t_comf - 2.5, name="90% lower", line=dict(color="#2196F3", dash="dot"),
                                     fill="tonexty", fillcolor="rgba(33,150,243,0.1)"))

    # Overlay actual data
    if not df_models.empty:
        fig_ashrae.add_trace(go.Scatter(
            x=df_models["t_out_mean"], y=df_models["neutral_temp"],
            mode="markers", name="Buildings (data)",
            marker=dict(size=6, color="orange", opacity=0.6),
        ))

    fig_ashrae.update_layout(
        xaxis_title="Prevailing Mean Outdoor Temperature (°C)",
        yaxis_title="Operative/Neutral Temperature (°C)",
        template="plotly_dark",
        title="ASHRAE 55 Adaptive Comfort Limits vs. Observed Neutral Temperatures",
    )
    st.plotly_chart(fig_ashrae, use_container_width=True)
