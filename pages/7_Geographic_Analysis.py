"""
Page 7 · Geographic Analysis
World map of study locations, climate-zone and country breakdowns.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.data_loader import load_merged, load_metadata
from utils.visualization import geo_map

st.set_page_config(page_title="Geographic Analysis", page_icon="🗺️", layout="wide")
st.title("🗺️ Geographic Analysis")
st.caption("Study locations · Climate zones · Country-level statistics")

with st.spinner("Loading…"):
    df = load_merged()
    meta = load_metadata()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Options")
    map_var = st.selectbox(
        "Color map by",
        ["cooling_type", "building_type", "climate", "region", "mean_pmv", "mean_ts", "n_records"],
        index=0,
    )
    bt_opts = sorted(df["building_type"].dropna().unique()) if "building_type" in df.columns else []
    sel_bt = st.multiselect("Building type", bt_opts, default=bt_opts)

mask = pd.Series(True, index=df.index)
if sel_bt and "building_type" in df.columns: mask &= df["building_type"].isin(sel_bt)
sub = df[mask].copy()

# ── Aggregate to building level ───────────────────────────────────────────────
agg = sub.groupby("building_id").agg(
    n_records=("building_id", "count"),
    mean_ts=("thermal_sensation", "mean"),
    mean_pmv=("pmv", "mean"),
).reset_index()

if "lat" in meta.columns and "lon" in meta.columns:
    meta_geo = meta[["building_id", "lat", "lon", "country", "city", "climate",
                      "cooling_type", "building_type", "region"]].copy()
    agg = agg.merge(meta_geo, on="building_id", how="left")
    agg = agg.dropna(subset=["lat", "lon"])
    agg["lat"] = pd.to_numeric(agg["lat"], errors="coerce")
    agg["lon"] = pd.to_numeric(agg["lon"], errors="coerce")
    agg = agg.dropna(subset=["lat", "lon"])

st.info(f"**{len(agg):,}** buildings plotted · **{sub['country'].nunique() if 'country' in sub.columns else '?'}** countries")

tabs = st.tabs([
    "🌍 World Map", "🏳️ Country Analysis", "🌤️ Climate Zones",
    "📊 Regional Stats", "🏢 Building Type Map",
])

# ── Tab 1: World map ──────────────────────────────────────────────────────────
with tabs[0]:
    st.subheader("Interactive World Map of Study Locations")
    if "lat" not in agg.columns:
        st.warning("Lat/lon coordinates not available — join with metadata.")
    else:
        color_col = map_var if map_var in agg.columns else "cooling_type"
        fig_map = px.scatter_geo(
            agg,
            lat="lat", lon="lon",
            color=color_col,
            size="n_records",
            size_max=25,
            hover_name="city" if "city" in agg.columns else "building_id",
            hover_data={"country": True, "cooling_type": True, "n_records": True,
                        "mean_ts": ":.2f", "mean_pmv": ":.2f"},
            projection="natural earth",
            template="plotly_dark",
            title=f"Study Locations — colored by {color_col}",
            color_continuous_scale="Viridis" if color_col in ["mean_pmv", "mean_ts", "n_records"] else None,
        )
        fig_map.update_layout(
            geo=dict(showland=True, landcolor="#2d3139", showocean=True,
                     oceancolor="#1a1f2e", showcountries=True, countrycolor="#555"),
            legend=dict(orientation="h", y=-0.15),
            height=550,
        )
        st.plotly_chart(fig_map, use_container_width=True)

# ── Tab 2: Country ────────────────────────────────────────────────────────────
with tabs[1]:
    st.subheader("Records per Country")
    if "country" in sub.columns:
        country_stats = sub.groupby("country").agg(
            n_records=("building_id", "count"),
            n_buildings=("building_id", "nunique"),
            mean_ts=("thermal_sensation", "mean"),
            mean_pmv=("pmv", "mean"),
        ).reset_index().sort_values("n_records", ascending=False).round(3)

        st.plotly_chart(
            px.bar(country_stats.head(25), x="country", y="n_records",
                   title="Top 25 Countries by Record Count",
                   template="plotly_dark", color="n_records",
                   color_continuous_scale="Blues"),
            use_container_width=True,
        )
        st.plotly_chart(
            px.choropleth(
                country_stats,
                locations="country",
                locationmode="country names",
                color="n_records",
                title="Records per Country (Choropleth)",
                template="plotly_dark",
                color_continuous_scale="YlOrRd",
            ),
            use_container_width=True,
        )
        st.dataframe(country_stats, use_container_width=True)

# ── Tab 3: Climate zones ──────────────────────────────────────────────────────
with tabs[2]:
    st.subheader("Köppen Climate Classification Analysis")
    if "climate" in sub.columns:
        climate_stats = sub.groupby("climate").agg(
            n_records=("building_id", "count"),
            mean_ts=("thermal_sensation", "mean"),
            mean_ta=("ta", "mean"),
            mean_pmv=("pmv", "mean"),
        ).reset_index().sort_values("n_records", ascending=False).round(3)

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                px.pie(climate_stats, names="climate", values="n_records",
                       title="Records by Climate Zone",
                       template="plotly_dark"),
                use_container_width=True,
            )
        with col2:
            st.plotly_chart(
                px.bar(climate_stats, x="climate", y="mean_ts", color="mean_ts",
                       title="Mean Thermal Sensation by Climate Zone",
                       template="plotly_dark", color_continuous_scale="RdBu_r"),
                use_container_width=True,
            )
        st.plotly_chart(
            px.scatter(climate_stats, x="mean_ta", y="mean_ts",
                       size="n_records", hover_name="climate",
                       title="Mean Air Temp vs Mean TS by Climate Zone",
                       template="plotly_dark", color="climate"),
            use_container_width=True,
        )

# ── Tab 4: Regional stats ─────────────────────────────────────────────────────
with tabs[3]:
    st.subheader("Regional Statistics")
    if "region" in sub.columns:
        region_stats = sub.groupby("region").agg(
            n_records=("building_id", "count"),
            n_buildings=("building_id", "nunique"),
            mean_ts=("thermal_sensation", "mean"),
            mean_ta=("ta", "mean"),
            mean_rh=("rh", "mean"),
            mean_pmv=("pmv", "mean"),
        ).reset_index().sort_values("n_records", ascending=False).round(3)
        st.dataframe(region_stats, use_container_width=True)
        st.plotly_chart(
            px.bar(region_stats, x="region", y="n_records",
                   color="region", title="Records per Region",
                   template="plotly_dark"),
            use_container_width=True,
        )

# ── Tab 5: Building map ───────────────────────────────────────────────────────
with tabs[4]:
    st.subheader("Building Type Distribution — Map")
    if "lat" in agg.columns and "building_type" in agg.columns:
        st.plotly_chart(
            px.scatter_geo(
                agg.dropna(subset=["lat", "lon", "building_type"]),
                lat="lat", lon="lon",
                color="building_type",
                size="n_records", size_max=20,
                hover_name="city" if "city" in agg.columns else "building_id",
                projection="natural earth",
                template="plotly_dark",
                title="Buildings by Type",
            ),
            use_container_width=True,
        )
