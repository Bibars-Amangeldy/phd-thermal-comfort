"""
Page 3 · Thermal Comfort Analysis
PMV/PPD compliance, SET, comfort categories.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.data_loader import load_merged
from utils.thermal_comfort import ts_to_label, comfort_category
from utils.visualization import pmv_vs_ts_scatter, boxplot, histogram

st.set_page_config(page_title="Thermal Comfort", page_icon="🌡️", layout="wide")
st.title("🌡️ Thermal Comfort Analysis")
st.caption("PMV/PPD · SET · Compliance · ASHRAE 55 / ISO 7730")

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

# Add comfort category column based on PMV
if "pmv" in sub.columns:
    sub["comfort_cat"] = sub["pmv"].apply(comfort_category)

st.info(f"Analysing **{len(sub):,}** records")

# ── KPIs ─────────────────────────────────────────────────────────────────────
if "pmv" in sub.columns:
    comfortable_pct = (sub["pmv"].between(-0.5, 0.5).sum() / sub["pmv"].notna().sum() * 100)
    acceptable_pct  = (sub["pmv"].between(-1.0, 1.0).sum() / sub["pmv"].notna().sum() * 100)
    mean_ppd = sub["ppd"].mean() if "ppd" in sub.columns else float("nan")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean PMV", f"{sub['pmv'].mean():.2f}")
    c2.metric("Comfortable (|PMV|≤0.5)", f"{comfortable_pct:.1f}%")
    c3.metric("Acceptable (|PMV|≤1.0)", f"{acceptable_pct:.1f}%")
    c4.metric("Mean PPD (%)", f"{mean_ppd:.1f}%" if not np.isnan(mean_ppd) else "—")

tabs = st.tabs([
    "📊 PMV Distribution", "📉 PPD Analysis", "⚖️ PMV vs TS",
    "🏢 By Building", "🌡️ SET Analysis", "📐 Compliance Table",
])

# ── Tab 1 ─────────────────────────────────────────────────────────────────────
with tabs[0]:
    st.subheader("PMV Distribution")
    if "pmv" in sub.columns:
        col_grp = st.selectbox("Group by", ["None", "cooling_type", "building_type", "season"])
        grp = None if col_grp == "None" else col_grp
        st.plotly_chart(histogram(sub, "pmv", color_col=grp,
                                   title="Predicted Mean Vote (PMV) Distribution"),
                        use_container_width=True)

        st.subheader("Comfort Category Breakdown")
        cat_counts = sub["comfort_cat"].value_counts().reset_index()
        st.plotly_chart(
            px.pie(cat_counts, names="comfort_cat", values="count",
                   title="PMV Comfort Categories", template="plotly_dark",
                   color_discrete_sequence=px.colors.qualitative.Set2),
            use_container_width=True,
        )

# ── Tab 2 ─────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.subheader("PPD — Predicted Percentage Dissatisfied")
    if "ppd" in sub.columns:
        st.plotly_chart(histogram(sub, "ppd", color_col="cooling_type",
                                   title="PPD Distribution (%) by Cooling Type"),
                        use_container_width=True)
        st.plotly_chart(boxplot(sub, "cooling_type", "ppd", color="building_type",
                                 title="PPD by Cooling Type"),
                        use_container_width=True)

# ── Tab 3 ─────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.subheader("PMV (Predicted) vs Thermal Sensation Vote (Actual)")
    st.markdown(
        "> PMV predicts thermal sensation on the ASHRAE–3 to +3 scale. "
        "Scatter below shows how well PMV matches actual occupant votes."
    )
    if "pmv" in sub.columns and "thermal_sensation" in sub.columns:
        st.plotly_chart(pmv_vs_ts_scatter(sub), use_container_width=True)

        # Bias analysis
        sub_bias = sub[["pmv", "thermal_sensation", "cooling_type"]].dropna()
        sub_bias["bias"] = sub_bias["pmv"] - sub_bias["thermal_sensation"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean Bias (PMV − TS)", f"{sub_bias['bias'].mean():.3f}")
        c2.metric("MAE", f"{sub_bias['bias'].abs().mean():.3f}")
        c3.metric("RMSE", f"{(sub_bias['bias']**2).mean()**0.5:.3f}")

        st.plotly_chart(histogram(sub_bias, "bias", color_col="cooling_type",
                                   title="PMV Prediction Bias (PMV − actual TS)"),
                        use_container_width=True)

# ── Tab 4 ─────────────────────────────────────────────────────────────────────
with tabs[3]:
    st.subheader("Thermal Comfort by Building Category")
    if "pmv" in sub.columns and "building_type" in sub.columns:
        st.plotly_chart(boxplot(sub, "building_type", "pmv", color="cooling_type",
                                 title="PMV Distribution by Building & Cooling Type"),
                        use_container_width=True)
    if "ppd" in sub.columns and "region" in sub.columns:
        region_ppd = sub.groupby("region")["ppd"].agg(["mean", "median", "std"]).reset_index().round(2)
        st.subheader("PPD by Region")
        st.dataframe(region_ppd, use_container_width=True)
        st.plotly_chart(
            px.bar(region_ppd, x="region", y="mean", error_y="std",
                   title="Mean PPD (%) by Region", template="plotly_dark",
                   color="mean", color_continuous_scale="Reds"),
            use_container_width=True,
        )

# ── Tab 5 ─────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.subheader("Standard Effective Temperature (SET)")
    if "set" in sub.columns:
        st.plotly_chart(histogram(sub, "set", color_col="cooling_type",
                                   title="SET Distribution by Cooling Type"),
                        use_container_width=True)
        set_stats = sub.groupby("cooling_type")["set"].describe().round(2)
        st.dataframe(set_stats, use_container_width=True)
    else:
        st.info("SET column not present in this dataset subset.")

# ── Tab 6: Compliance table ───────────────────────────────────────────────────
with tabs[5]:
    st.subheader("ASHRAE 55 Compliance Summary by Building & Cooling Type")
    if "pmv" in sub.columns and "building_type" in sub.columns:
        grps = sub.groupby(["building_type", "cooling_type"])
        rows = []
        for (bt, ct), g in grps:
            pmv_valid = g["pmv"].dropna()
            if len(pmv_valid) < 5:
                continue
            rows.append({
                "Building Type": bt, "Cooling Type": ct,
                "N": len(pmv_valid),
                "Mean PMV": round(pmv_valid.mean(), 3),
                "Comfortable % (|PMV|≤0.5)": round(pmv_valid.between(-0.5, 0.5).mean() * 100, 1),
                "Acceptable % (|PMV|≤1.0)": round(pmv_valid.between(-1.0, 1.0).mean() * 100, 1),
                "Mean PPD (%)": round(g["ppd"].mean(), 1) if "ppd" in g.columns else np.nan,
            })
        compliance_df = pd.DataFrame(rows)
        st.dataframe(compliance_df, use_container_width=True)
        csv = compliance_df.to_csv(index=False).encode()
        st.download_button("⬇️ Download compliance table", csv, "compliance.csv")
