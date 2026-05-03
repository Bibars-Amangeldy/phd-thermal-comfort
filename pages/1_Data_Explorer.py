"""
Page 1 · Data Explorer
Browse, filter, and export the ASHRAE DB-II dataset.
"""
import streamlit as st
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.data_loader import load_merged, load_metadata, load_measurements, NUMERIC_COLS, CATEGORICAL_COLS

st.set_page_config(page_title="Data Explorer", page_icon="📋", layout="wide")
st.title("📋 Data Explorer")
st.caption("Browse the ASHRAE Global Thermal Comfort Database II · v2.1.0")

# ── Load data ────────────────────────────────────────────────────────────────
with st.spinner("Loading dataset…"):
    df = load_merged()
    meta = load_metadata()

st.success(f"✅  Loaded **{len(df):,}** records · **{df['building_id'].nunique():,}** buildings · "
           f"**{df['country'].nunique() if 'country' in df.columns else '?'}** countries")

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔧 Filters")

    bt_opts = sorted(df["building_type"].dropna().unique().tolist()) if "building_type" in df.columns else []
    ct_opts = sorted(df["cooling_type"].dropna().unique().tolist()) if "cooling_type" in df.columns else []
    reg_opts = sorted(df["region"].dropna().unique().tolist()) if "region" in df.columns else []
    clim_opts = sorted(df["climate"].dropna().unique().tolist()) if "climate" in df.columns else []

    sel_bt  = st.multiselect("Building type", bt_opts, default=bt_opts)
    sel_ct  = st.multiselect("Cooling type",  ct_opts, default=ct_opts)
    sel_reg = st.multiselect("Region",        reg_opts, default=reg_opts)
    ta_rng  = st.slider("Air temperature range (°C)", 10.0, 45.0, (15.0, 35.0))
    drop_na_ts = st.toggle("Require thermal sensation vote", value=True)

mask = pd.Series(True, index=df.index)
if sel_bt  and "building_type" in df.columns: mask &= df["building_type"].isin(sel_bt)
if sel_ct  and "cooling_type"  in df.columns: mask &= df["cooling_type"].isin(sel_ct)
if sel_reg and "region"        in df.columns: mask &= df["region"].isin(sel_reg)
if "ta" in df.columns: mask &= df["ta"].between(*ta_rng)
if drop_na_ts and "thermal_sensation" in df.columns: mask &= df["thermal_sensation"].notna()
filtered = df[mask].copy()

st.info(f"**{len(filtered):,}** records match your filters ({len(filtered)/len(df)*100:.1f}%)")

# ── Metrics row ───────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Records", f"{len(filtered):,}")
col2.metric("Buildings", f"{filtered['building_id'].nunique():,}" if "building_id" in filtered.columns else "—")
col3.metric("Countries", f"{filtered['country'].nunique():,}" if "country" in filtered.columns else "—")
col4.metric("Mean Ta (°C)", f"{filtered['ta'].mean():.1f}" if "ta" in filtered.columns else "—")
col5.metric("Mean TS", f"{filtered['thermal_sensation'].mean():.2f}" if "thermal_sensation" in filtered.columns else "—")

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_data, tab_meta, tab_dtypes = st.tabs(["📄 Measurements", "🏢 Metadata", "📐 Schema"])

with tab_data:
    st.subheader("Measurements table (filtered)")
    show_cols = st.multiselect(
        "Select columns to display",
        options=filtered.columns.tolist(),
        default=[c for c in ["building_id", "country", "cooling_type", "season",
                              "ta", "rh", "vel", "met", "clo", "thermal_sensation",
                              "pmv", "ppd", "t_out"] if c in filtered.columns],
    )
    n_show = st.select_slider("Rows to show", [50, 200, 500, 1000, 5000], value=200)
    st.dataframe(filtered[show_cols].head(n_show), use_container_width=True, height=420)

    csv = filtered[show_cols].to_csv(index=False).encode()
    st.download_button("⬇️ Download filtered CSV", csv, "ashrae_filtered.csv", "text/csv")

with tab_meta:
    st.subheader("Building metadata")
    st.dataframe(meta, use_container_width=True, height=420)
    csv_meta = meta.to_csv(index=False).encode()
    st.download_button("⬇️ Download metadata CSV", csv_meta, "ashrae_metadata.csv", "text/csv")

with tab_dtypes:
    st.subheader("Column schema")
    schema = pd.DataFrame({
        "dtype": filtered.dtypes.astype(str),
        "non_null": filtered.notna().sum(),
        "null_%": (filtered.isna().mean() * 100).round(1),
        "unique": filtered.nunique(),
    })
    st.dataframe(schema, use_container_width=True)
