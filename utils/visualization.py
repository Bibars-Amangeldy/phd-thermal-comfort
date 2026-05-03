"""
Shared visualization helpers (Plotly-based).
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = px.colors.qualitative.Plotly

# ── Generic helpers ───────────────────────────────────────────────────────────

def histogram(df: pd.DataFrame, col: str, color_col: str | None = None,
              title: str | None = None) -> go.Figure:
    fig = px.histogram(
        df, x=col, color=color_col, nbins=50,
        title=title or f"Distribution of {col}",
        template="plotly_dark", barmode="overlay", opacity=0.75,
    )
    fig.update_layout(legend=dict(orientation="h", y=-0.2))
    return fig


def boxplot(df: pd.DataFrame, x: str, y: str, color: str | None = None,
            title: str | None = None) -> go.Figure:
    fig = px.box(
        df, x=x, y=y, color=color,
        title=title or f"{y} by {x}",
        template="plotly_dark",
    )
    return fig


def scatter(df: pd.DataFrame, x: str, y: str, color: str | None = None,
            size: str | None = None, hover_data: list | None = None,
            title: str | None = None, opacity: float = 0.5) -> go.Figure:
    fig = px.scatter(
        df.sample(min(5000, len(df)), random_state=42),
        x=x, y=y, color=color, size=size, hover_data=hover_data,
        title=title or f"{y} vs {x}",
        template="plotly_dark", opacity=opacity,
    )
    return fig


def heatmap_corr(df: pd.DataFrame, cols: list, title: str = "Correlation Matrix") -> go.Figure:
    corr = df[cols].dropna().corr()
    fig = px.imshow(
        corr, text_auto=".2f", aspect="auto",
        color_continuous_scale="RdBu_r",
        title=title, template="plotly_dark",
    )
    fig.update_layout(coloraxis_showscale=True)
    return fig


def geo_map(df: pd.DataFrame, lat: str = "lat", lon: str = "lon",
            color: str | None = None, size: str | None = None,
            hover_name: str | None = None) -> go.Figure:
    fig = px.scatter_geo(
        df, lat=lat, lon=lon, color=color, size=size,
        hover_name=hover_name,
        projection="natural earth", template="plotly_dark",
        title="Geographic Distribution of Studies",
    )
    fig.update_layout(geo=dict(showland=True, landcolor="#2d3139",
                                showocean=True, oceancolor="#1a1f2e"))
    return fig


def confusion_matrix_plot(cm: np.ndarray, labels: list,
                           title: str = "Confusion Matrix") -> go.Figure:
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    text = [[f"{v:.0f}%" for v in row] for row in cm_pct]
    fig = px.imshow(
        cm, x=labels, y=labels, text_auto=False,
        color_continuous_scale="Blues", title=title,
        template="plotly_dark",
    )
    for i, row in enumerate(text):
        for j, val in enumerate(row):
            fig.add_annotation(x=j, y=i, text=val, showarrow=False,
                                font=dict(color="white", size=13))
    return fig


def feature_importance_plot(fi_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    top = fi_df.head(top_n)
    fig = px.bar(
        top, x="importance", y="feature", orientation="h",
        title=f"Top {top_n} Feature Importances",
        template="plotly_dark",
        color="importance", color_continuous_scale="Viridis",
    )
    fig.update_layout(yaxis=dict(autorange="reversed"))
    return fig


def thermal_sensation_dist(df: pd.DataFrame, group: str | None = None) -> go.Figure:
    col = "thermal_sensation"
    if col not in df.columns:
        return go.Figure()
    sub = df[[col] + ([group] if group and group in df.columns else [])].dropna()
    bins = list(range(-4, 5))
    ts_labels = [-3, -2, -1, 0, 1, 2, 3]
    ts_text = ["Cold", "Cool", "Sl.Cool", "Neutral", "Sl.Warm", "Warm", "Hot"]
    label_map = dict(zip(ts_labels, ts_text))
    sub["ts_label"] = sub[col].round().astype(int).map(label_map).fillna("Other")
    order = ts_text
    fig = px.histogram(
        sub, x="ts_label", color=group or None,
        category_orders={"ts_label": order},
        title="Thermal Sensation Vote Distribution",
        template="plotly_dark", barmode="group",
    )
    return fig


def pmv_vs_ts_scatter(df: pd.DataFrame) -> go.Figure:
    sub = df[["pmv", "thermal_sensation"]].dropna()
    sub = sub.sample(min(4000, len(sub)), random_state=42)
    fig = px.scatter(
        sub, x="pmv", y="thermal_sensation",
        opacity=0.3, trendline="ols",
        title="Predicted vs Actual Thermal Sensation (PMV vs TS vote)",
        template="plotly_dark",
        labels={"pmv": "PMV (predicted)", "thermal_sensation": "TS vote (actual)"},
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    return fig


def embedding_plot(emb_df: pd.DataFrame, color_series: pd.Series | None = None,
                   cols: tuple = ("PC1", "PC2"),
                   title: str = "Dimensionality Reduction") -> go.Figure:
    plot_df = emb_df[[cols[0], cols[1]]].copy()
    if color_series is not None:
        plot_df["color"] = color_series.values[:len(plot_df)]
        fig = px.scatter(plot_df, x=cols[0], y=cols[1], color="color",
                          title=title, template="plotly_dark", opacity=0.6)
    else:
        fig = px.scatter(plot_df, x=cols[0], y=cols[1],
                          title=title, template="plotly_dark", opacity=0.6)
    return fig


def adaptive_comfort_plot(df_models: pd.DataFrame) -> go.Figure:
    """Reproduce the ASHRAE adaptive comfort scatter + regression."""
    if df_models.empty:
        return go.Figure()
    colors = {"Air Conditioned": "#e41a1c",
              "Mixed Mode": "#ff7f00",
              "Naturally Ventilated": "#377eb8"}
    fig = go.Figure()
    for ctype, grp in df_models.groupby("cooling_type"):
        ct_title = ctype.title()
        color = colors.get(ct_title, "#888888")
        size = np.clip(grp["records"] / grp["records"].max() * 30, 3, 30)
        fig.add_trace(go.Scatter(
            x=grp["t_out_mean"], y=grp["neutral_temp"],
            mode="markers",
            name=ct_title,
            marker=dict(size=size, color=color, opacity=0.5),
            text=grp.get("building_id", grp.index),
        ))
        # weighted regression line
        if len(grp) >= 3:
            try:
                w = grp["records"].values
                p = np.polyfit(grp["t_out_mean"], grp["neutral_temp"], 1, w=w)
                xs = np.linspace(grp["t_out_mean"].min(), grp["t_out_mean"].max(), 50)
                fig.add_trace(go.Scatter(
                    x=xs, y=np.polyval(p, xs),
                    mode="lines", name=f"{ct_title} (WLS)",
                    line=dict(color=color, width=2),
                ))
            except Exception:
                pass
    fig.update_layout(
        title="Adaptive Comfort Model — Neutral Temperature vs Outdoor Temperature",
        xaxis_title="Mean Outdoor Temperature (°C)",
        yaxis_title="Neutral Temperature (°C)",
        template="plotly_dark",
        legend=dict(orientation="h", y=-0.2),
    )
    return fig
