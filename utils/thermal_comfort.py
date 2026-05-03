"""
Thermal comfort calculations: PMV/PPD, SET, Adaptive Comfort Model.
Uses pythermalcomfort for standards-compliant calculations.
"""
import numpy as np
import pandas as pd

try:
    from pythermalcomfort.models import pmv_ppd, set_tmp, adaptive_ashrae
    from pythermalcomfort.utilities import v_relative
    PYTHERMAL_AVAILABLE = True
except Exception:
    PYTHERMAL_AVAILABLE = False


def compute_pmv_row(row: pd.Series) -> tuple:
    """Compute PMV and PPD for a single row. Returns (pmv, ppd)."""
    if not PYTHERMAL_AVAILABLE:
        return np.nan, np.nan
    try:
        vel = float(row.get("vel_r", row.get("vel", 0.1)))
        result = pmv_ppd(
            tdb=float(row["ta"]),
            tr=float(row.get("tr", row["ta"])),
            vr=max(vel, 0.0),
            rh=float(row["rh"]),
            met=float(row.get("met", 1.2)),
            clo=float(row.get("clo_d", row.get("clo", 1.0))),
            standard="ASHRAE",
            limit_inputs=False,
        )
        return result["pmv"], result["ppd"]
    except Exception:
        return np.nan, np.nan


def compute_adaptive_ashrae(row: pd.Series) -> tuple:
    """Compute ASHRAE 55 adaptive comfort limits. Returns (t_comf_lower_80, t_comf_upper_80)."""
    if not PYTHERMAL_AVAILABLE:
        return np.nan, np.nan
    try:
        t_out = float(row.get("t_mot_isd", row.get("t_out_isd", row.get("t_out", np.nan))))
        if np.isnan(t_out):
            return np.nan, np.nan
        result = adaptive_ashrae(tdb=float(row["ta"]), tr=float(row.get("tr", row["ta"])),
                                  t_running_mean=t_out, v=0.1)
        return result["tmp_cmf_80_low"], result["tmp_cmf_80_up"]
    except Exception:
        return np.nan, np.nan


def ts_to_label(ts: float) -> str:
    """Map ASHRAE thermal sensation vote to text label."""
    mapping = {-3: "Cold", -2: "Cool", -1: "Slightly Cool",
                0: "Neutral", 1: "Slightly Warm", 2: "Warm", 3: "Hot"}
    if pd.isna(ts):
        return "Unknown"
    return mapping.get(int(round(ts)), str(ts))


def compute_neutral_temp(bldg_df: pd.DataFrame) -> float | None:
    """
    Estimate the neutral temperature for a building using the
    Humphreys/Nicol regression: TS ~ ta (intercept = neutral T at TS=0).
    """
    try:
        import statsmodels.formula.api as smf
        sub = bldg_df[["ta", "thermal_sensation"]].dropna()
        if len(sub) < 5:
            return None
        model = smf.ols("ta ~ thermal_sensation", data=sub).fit()
        if model.pvalues.get("Intercept", 1.0) < 0.05:
            return float(model.params["Intercept"])
    except Exception:
        pass
    return None


def comfort_category(pmv: float) -> str:
    """Classify PMV into comfort category."""
    if pd.isna(pmv):
        return "Unknown"
    if -0.5 <= pmv <= 0.5:
        return "Comfortable"
    if -1.0 <= pmv <= 1.0:
        return "Acceptable"
    return "Uncomfortable"
