"""
Data loader for ASHRAE Global Thermal Comfort Database II (v2.1.0).
Downloads directly from the official GitHub repository with local caching.
"""
import os
import hashlib
import pandas as pd
import numpy as np
import streamlit as st

# Official dataset URLs
METADATA_URL = (
    "https://github.com/CenterForTheBuiltEnvironment/ashrae-db-II"
    "/raw/master/v2.1.0/db_metadata.csv"
)
MEASUREMENTS_URL = (
    "https://github.com/CenterForTheBuiltEnvironment/ashrae-db-II"
    "/raw/master/v2.1.0/db_measurements_v2.1.0.csv.gz"
)

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
META_CACHE = os.path.join(CACHE_DIR, "db_metadata.csv")
MEAS_CACHE = os.path.join(CACHE_DIR, "db_measurements_v2.1.0.csv.gz")


# ── Thermal sensation labels ──────────────────────────────────────────────────
TS_LABELS = {
    -3: "Cold",
    -2: "Cool",
    -1: "Slightly Cool",
     0: "Neutral",
     1: "Slightly Warm",
     2: "Warm",
     3: "Hot",
}

NUMERIC_COLS = [
    "ta", "tr", "tg", "top", "rh", "vel", "vel_r",
    "met", "clo", "clo_d",
    "thermal_sensation", "pmv", "pmv_ce", "ppd", "ppd_ce", "set",
    "t_out", "rh_out", "t_out_isd", "rh_out_isd", "t_mot_isd",
    "age", "ht", "wt",
    "activity_10", "activity_20", "activity_30", "activity_60",
]

CATEGORICAL_COLS = [
    "region", "country", "city", "climate",
    "building_type", "cooling_type", "season", "gender",
    "thermal_acceptability", "thermal_preference",
]


@st.cache_data(show_spinner="Downloading ASHRAE DB-II metadata…")
def load_metadata() -> pd.DataFrame:
    """Load building-level metadata table."""
    if os.path.exists(META_CACHE):
        df = pd.read_csv(META_CACHE, low_memory=False)
    else:
        df = pd.read_csv(METADATA_URL, low_memory=False)
        os.makedirs(CACHE_DIR, exist_ok=True)
        df.to_csv(META_CACHE, index=False)
    # Drop unnamed index columns if present
    df = df.loc[:, ~df.columns.str.match(r"^(Unnamed|index)$")]
    return df


@st.cache_data(show_spinner="Downloading ASHRAE DB-II measurements (≈ 30 MB)…")
def load_measurements() -> pd.DataFrame:
    """Load the full measurements table."""
    if os.path.exists(MEAS_CACHE):
        df = pd.read_csv(MEAS_CACHE, low_memory=False)
    else:
        df = pd.read_csv(MEASUREMENTS_URL, low_memory=False)
        os.makedirs(CACHE_DIR, exist_ok=True)
        df.to_csv(MEAS_CACHE, index=False)
    # Drop unnamed index columns if present
    df = df.loc[:, ~df.columns.str.match(r"^(Unnamed|index)$")]
    return df


@st.cache_data(show_spinner="Merging tables…")
def load_merged() -> pd.DataFrame:
    """Return measurements left-joined with key metadata fields."""
    meas = load_measurements()
    meta = load_metadata()
    meta_cols = [
        "building_id", "region", "country", "city",
        "climate", "building_type", "cooling_type",
        "lat", "lon", "timezone",
    ]
    meta_sub = meta[[c for c in meta_cols if c in meta.columns]]
    merged = meas.merge(meta_sub, on="building_id", how="left")
    return merged


def get_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive stats for numeric columns present in df."""
    cols = [c for c in NUMERIC_COLS if c in df.columns]
    return df[cols].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T


def filter_df(
    df: pd.DataFrame,
    building_types: list | None = None,
    cooling_types: list | None = None,
    regions: list | None = None,
    climates: list | None = None,
    ta_range: tuple | None = None,
    drop_na_ts: bool = True,
) -> pd.DataFrame:
    """Apply sidebar filters to the merged DataFrame."""
    mask = pd.Series(True, index=df.index)
    if building_types and "building_type" in df.columns:
        mask &= df["building_type"].isin(building_types)
    if cooling_types and "cooling_type" in df.columns:
        mask &= df["cooling_type"].isin(cooling_types)
    if regions and "region" in df.columns:
        mask &= df["region"].isin(regions)
    if climates and "climate" in df.columns:
        mask &= df["climate"].isin(climates)
    if ta_range and "ta" in df.columns:
        mask &= df["ta"].between(*ta_range)
    if drop_na_ts and "thermal_sensation" in df.columns:
        mask &= df["thermal_sensation"].notna()
    return df[mask].copy()
