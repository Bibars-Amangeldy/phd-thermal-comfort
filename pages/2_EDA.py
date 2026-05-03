"""
Page 2 · Exploratory Data Analysis
Distributions, correlations, seasonal and building-type breakdowns.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.data_loader import load_merged, NUMERIC_COLS
from utils.visualization import histogram, boxplot, heatmap_corr, thermal_sensation_dist

st.set_page_config(page_title="EDA", page_icon="📊", layout="wide")
st.title("📊 Exploratory Data Analysis")

with st.spinner("Loading…"):
    df = load_merged()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Filters")
    bt_opts = sorted(df["building_type"].dropna().unique()) if "building_type" in df.columns else []
    ct_opts = sorted(df["cooling_type"].dropna().unique()) if "cooling_type" in df.columns else []
    sel_bt = st.multiselect("Building type", bt_opts, default=bt_opts)
    sel_ct = st.multiselect("Cooling type",  ct_opts, default=ct_opts)
    ta_rng = st.slider("Air temp range (°C)", 10.0, 45.0, (15.0, 35.0))

mask = pd.Series(True, index=df.index)
if sel_bt and "building_type" in df.columns: mask &= df["building_type"].isin(sel_bt)
if sel_ct and "cooling_type"  in df.columns: mask &= df["cooling_type"].isin(sel_ct)
if "ta"   in df.columns: mask &= df["ta"].between(*ta_rng)
sub = df[mask].copy()

st.info(f"Analysing **{len(sub):,}** records")

# ── Tab layout ────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📈 Distributions", "🔑 Key Variables", "🔗 Correlations",
    "🏢 By Building Type", "🌡️ Thermal Sensation", "❌ Missing Data",
])

# ── Tab 1: Distributions ─────────────────────────────────────────────────────
with tabs[0]:
    st.subheader("Variable Distributions")
    num_cols = [c for c in NUMERIC_COLS if c in sub.columns and sub[c].notna().sum() > 100]
    sel_col = st.selectbox("Select variable", num_cols, index=num_cols.index("ta") if "ta" in num_cols else 0)
    col_grp = st.selectbox("Group by (optional)", ["None"] + ["cooling_type", "building_type", "season", "region"])
    grp = None if col_grp == "None" else col_grp
    fig = histogram(sub, sel_col, color_col=grp)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Box plots – Environmental Variables")
    env_vars = ["ta", "rh", "vel", "met", "clo"]
    env_available = [c for c in env_vars if c in sub.columns]
    sel_env = st.selectbox("Y axis", env_available)
    x_var = st.selectbox("X axis (group)", ["cooling_type", "building_type", "season", "region"])
    if x_var in sub.columns:
        st.plotly_chart(boxplot(sub, x=x_var, y=sel_env, color=x_var), use_container_width=True)

# ── Tab 2: Key Variables ──────────────────────────────────────────────────────
with tabs[1]:
    st.subheader("Key Environmental Parameters — Summary Statistics")
    key_cols = [c for c in ["ta", "tr", "tg", "rh", "vel", "met", "clo", "t_out", "pmv", "ppd"]
                if c in sub.columns]
    desc = sub[key_cols].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T.round(2)
    st.dataframe(desc, use_container_width=True)

    st.subheader("Year-over-year record count")
    if "year" in sub.columns or "timestamp" in sub.columns:
        time_col = "year" if "year" in sub.columns else "timestamp"
        yearly = sub.groupby(time_col).size().reset_index(name="count")
        st.plotly_chart(
            px.bar(yearly, x=time_col, y="count",
                   title="Records per Year", template="plotly_dark"),
            use_container_width=True,
        )

    st.subheader("Clothing (clo) vs Air Temperature")
    if "clo" in sub.columns and "ta" in sub.columns:
        sample = sub[["ta", "clo", "cooling_type"]].dropna().sample(min(3000, len(sub)), random_state=42)
        st.plotly_chart(
            px.scatter(sample, x="ta", y="clo", color="cooling_type",
                       opacity=0.4, trendline="lowess",
                       title="Clothing Insulation vs Air Temperature",
                       template="plotly_dark"),
            use_container_width=True,
        )

# ── Tab 3: Correlations ───────────────────────────────────────────────────────
with tabs[2]:
    st.subheader("Correlation Matrix")
    corr_cols = [c for c in ["ta", "tr", "rh", "vel", "met", "clo",
                              "thermal_sensation", "pmv", "ppd", "t_out", "t_mot_isd"]
                 if c in sub.columns]
    st.plotly_chart(heatmap_corr(sub, corr_cols), use_container_width=True)

    st.subheader("Scatter: PMV vs Thermal Sensation")
    if "pmv" in sub.columns and "thermal_sensation" in sub.columns:
        sample = sub[["pmv", "thermal_sensation", "cooling_type"]].dropna()
        sample = sample.sample(min(4000, len(sample)), random_state=42)
        st.plotly_chart(
            px.scatter(sample, x="pmv", y="thermal_sensation", color="cooling_type",
                       opacity=0.3, trendline="ols",
                       title="PMV vs Actual Thermal Sensation Vote",
                       template="plotly_dark"),
            use_container_width=True,
        )

# ── Tab 4: Building Type ──────────────────────────────────────────────────────
with tabs[3]:
    st.subheader("Building Type Breakdown")
    if "building_type" in sub.columns:
        bt_counts = sub["building_type"].value_counts().reset_index()
        st.plotly_chart(
            px.bar(bt_counts, x="building_type", y="count",
                   color="building_type", title="Records per Building Type",
                   template="plotly_dark"),
            use_container_width=True,
        )
        st.subheader("Mean Thermal Sensation by Building Type & Cooling Type")
        if "cooling_type" in sub.columns and "thermal_sensation" in sub.columns:
            pivot = sub.groupby(["building_type", "cooling_type"])["thermal_sensation"].mean().reset_index()
            st.plotly_chart(
                px.bar(pivot, x="building_type", y="thermal_sensation",
                       color="cooling_type", barmode="group",
                       title="Mean Thermal Sensation Vote",
                       template="plotly_dark"),
                use_container_width=True,
            )

# ── Tab 5: Thermal Sensation ──────────────────────────────────────────────────
with tabs[4]:
    st.subheader("Thermal Sensation Vote Distribution")
    grp_ts = st.selectbox("Group by", ["None", "cooling_type", "building_type", "season", "region"],
                           key="ts_grp")
    fig_ts = thermal_sensation_dist(sub, group=None if grp_ts == "None" else grp_ts)
    st.plotly_chart(fig_ts, use_container_width=True)

    st.subheader("Thermal Sensation by Season")
    if "season" in sub.columns and "thermal_sensation" in sub.columns:
        st.plotly_chart(
            boxplot(sub, x="season", y="thermal_sensation", color="cooling_type",
                    title="Thermal Sensation by Season"),
            use_container_width=True,
        )

# ── Tab 6: Missing Data ───────────────────────────────────────────────────────
with tabs[5]:
    st.subheader("Missing Data Analysis")
    miss = sub.isna().mean().sort_values(ascending=False) * 100
    miss_df = miss[miss > 0].reset_index()
    miss_df.columns = ["Column", "Missing %"]
    st.plotly_chart(
        px.bar(miss_df, x="Column", y="Missing %",
               title="Percentage of Missing Values per Column",
               template="plotly_dark", color="Missing %",
               color_continuous_scale="Reds"),
        use_container_width=True,
    )
    st.dataframe(miss_df, use_container_width=True)
