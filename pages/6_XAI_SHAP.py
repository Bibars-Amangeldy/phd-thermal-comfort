"""
Page 6 · XAI & SHAP
SHAP values, feature importance, waterfall and beeswarm plots.
Compatible with SHAP 0.41+  (3-D ndarray output: n_samples × n_features × n_classes)
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.data_loader import load_merged
from utils.ml_models import (
    train_evaluate, compute_shap, feature_importance_df,
    BASE_FEATURES, EXTENDED_FEATURES, TARGET_TS_CAT,
)
from utils.visualization import feature_importance_plot

st.set_page_config(page_title="XAI & SHAP", page_icon="🔍", layout="wide")
st.title("🔍 Explainable AI — SHAP Analysis")
st.caption("SHAP v0.51 · TreeExplainer · Feature importance · Model interpretability")

# ── Helper: extract class-slice from 3-D SHAP array ─────────────────────────
def get_class_shap(shap_vals: np.ndarray, class_idx: int) -> np.ndarray:
    """
    shap_vals shape:
      - (n_samples, n_features, n_classes)  → multi-class
      - (n_samples, n_features)             → binary / regression
    Returns (n_samples, n_features) slice for the requested class.
    """
    if shap_vals.ndim == 3:
        return shap_vals[:, :, class_idx]
    return shap_vals   # binary / regression, single matrix

# ── Load data ─────────────────────────────────────────────────────────────────
with st.spinner("Loading dataset…"):
    df = load_merged()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Options")
    feat_set = st.radio("Feature set", ["Base (6)", "Extended (14)"])
    features = BASE_FEATURES if feat_set.startswith("Base") else EXTENDED_FEATURES
    features = [f for f in features if f in df.columns]
    model_choice = st.selectbox("Model for SHAP",
                                 ["Random Forest", "XGBoost", "LightGBM"],
                                 index=0)
    max_rows = st.number_input("Max training rows", 1000, 50000, 20000, step=1000)
    shap_samples = st.slider("SHAP explanation samples", 100, 1000, 300)

    st.divider()
    st.header("Data Filters")
    bt_opts = sorted(df["building_type"].dropna().unique()) if "building_type" in df.columns else []
    ct_opts = sorted(df["cooling_type"].dropna().unique()) if "cooling_type" in df.columns else []
    sel_bt = st.multiselect("Building type", bt_opts, default=bt_opts)
    sel_ct = st.multiselect("Cooling type",  ct_opts, default=ct_opts)

mask = pd.Series(True, index=df.index)
if sel_bt and "building_type" in df.columns: mask &= df["building_type"].isin(sel_bt)
if sel_ct and "cooling_type"  in df.columns: mask &= df["cooling_type"].isin(sel_ct)
sub = df[mask].dropna(subset=["thermal_sensation"]).copy()
if len(sub) > max_rows:
    sub = sub.sample(max_rows, random_state=42)

st.info(f"Dataset: **{len(sub):,}** records · {len(features)} features: `{'`, `'.join(features)}`")

# ── Train + SHAP ──────────────────────────────────────────────────────────────
if st.button("🚀 Train model & compute SHAP", type="primary"):
    # 1. Train
    with st.spinner(f"Training {model_choice}…"):
        results = train_evaluate(sub, features=features, target=TARGET_TS_CAT,
                                  test_size=0.2, selected_models=[model_choice])

    if model_choice not in results or "error" in results[model_choice]:
        err = results.get(model_choice, {}).get("error", "unknown error")
        st.error(f"Training failed: {err}")
        st.stop()

    res = results[model_choice]
    st.success(f"✅ **{model_choice}** — accuracy: **{res['accuracy']*100:.2f}%** · "
               f"F1-macro: **{res['f1_macro']:.4f}**")

    # 2. SHAP
    X_test_df = pd.DataFrame(res["X_test"], columns=res["feature_names"])
    with st.spinner(f"Computing SHAP values on {shap_samples} samples…"):
        shap_vals, explainer, shap_sample = compute_shap(
            res["model"], X_test_df, max_samples=shap_samples
        )

    if shap_vals is None:
        st.error(
            "SHAP computation failed. "
            "TreeExplainer only works with tree-based models (RF, XGBoost, LightGBM). "
            "Try switching model."
        )
        st.stop()

    st.success(f"✅ SHAP values computed — array shape: `{shap_vals.shape}`")

    # Store in session
    st.session_state.update({
        "shap_vals": shap_vals,
        "shap_sample": shap_sample,
        "shap_res": res,
        "shap_feature_names": res["feature_names"],
        "shap_classes": list(res["classes"]) if res["classes"] is not None else ["class_0"],
    })

# ── Display results ───────────────────────────────────────────────────────────
if "shap_vals" not in st.session_state:
    st.info(
        "👆 Configure options and click **Train model & compute SHAP** above.\n\n"
        "SHAP (SHapley Additive exPlanations) attributes the contribution of each "
        "feature to every individual prediction, enabling full model transparency."
    )
    st.markdown("""
    ### How it works
    | Plot | Description |
    |------|-------------|
    | **Bar (mean |SHAP|)** | Global importance — which features matter most on average |
    | **Beeswarm** | Distribution of each feature's impact across all predictions |
    | **Waterfall** | Explains a single prediction step-by-step |
    | **Dependence** | How one feature's SHAP value changes with its raw value |
    """)
    st.stop()

# ── Unpack session state ──────────────────────────────────────────────────────
shap_vals      = st.session_state["shap_vals"]          # (n, f) or (n, f, c)
shap_sample    = st.session_state["shap_sample"]        # DataFrame
res            = st.session_state["shap_res"]
feature_names  = st.session_state["shap_feature_names"]
classes        = st.session_state["shap_classes"]
n_classes      = shap_vals.shape[2] if shap_vals.ndim == 3 else 1
is_multiclass  = shap_vals.ndim == 3

# ── Class selector (shared across tabs) ──────────────────────────────────────
if is_multiclass:
    sel_class_name = st.selectbox(
        "📌 Active class for per-class plots",
        classes,
        index=0,
        help="Selects which class's SHAP values to display in Waterfall & Dependence tabs.",
    )
    sel_class_idx = classes.index(sel_class_name)
else:
    sel_class_idx = 0
    sel_class_name = classes[0]

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_bar, tab_bee, tab_wf, tab_dep, tab_raw = st.tabs([
    "📊 Global Importance", "🐝 Beeswarm",
    "🌊 Waterfall", "🔗 Dependence", "📋 Raw Values",
])

# ── Tab 1: Global Importance ─────────────────────────────────────────────────
with tab_bar:
    st.subheader("Global Feature Importance — Mean |SHAP|")

    if is_multiclass:
        # Mean |SHAP| averaged across all classes → shape (n_samples, n_features)
        mean_abs_all = np.abs(shap_vals).mean(axis=2)   # (n, f)
    else:
        mean_abs_all = np.abs(shap_vals)                 # (n, f)

    mean_per_feature = mean_abs_all.mean(axis=0)         # (f,)
    fi_global = pd.DataFrame({
        "Feature": feature_names,
        "Mean |SHAP| (all classes)": mean_per_feature,
    }).sort_values("Mean |SHAP| (all classes)", ascending=False)

    fig_global = px.bar(
        fi_global, x="Mean |SHAP| (all classes)", y="Feature",
        orientation="h", template="plotly_dark",
        title="Mean |SHAP| — Average impact across all predictions",
        color="Mean |SHAP| (all classes)", color_continuous_scale="Plasma",
    )
    fig_global.update_layout(yaxis=dict(autorange="reversed"), height=400)
    st.plotly_chart(fig_global, use_container_width=True)

    if is_multiclass:
        st.subheader("Per-Class Feature Importance")
        class_fi_rows = []
        for ci, cname in enumerate(classes):
            sv_c = get_class_shap(shap_vals, ci)          # (n, f)
            mean_c = np.abs(sv_c).mean(axis=0)             # (f,)
            for fi_val, fname in zip(mean_c, feature_names):
                class_fi_rows.append({"Class": cname, "Feature": fname, "Mean |SHAP|": fi_val})
        class_fi_df = pd.DataFrame(class_fi_rows)
        fig_class = px.bar(
            class_fi_df, x="Mean |SHAP|", y="Feature",
            color="Class", orientation="h", barmode="group",
            template="plotly_dark",
            title="Mean |SHAP| per Feature per Class",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_class.update_layout(yaxis=dict(autorange="reversed"), height=420)
        st.plotly_chart(fig_class, use_container_width=True)

    # Also show model feature importances
    with st.expander("Model-native feature importances (for comparison)"):
        fi_native = feature_importance_df(res["model"], feature_names)
        if not fi_native.empty:
            st.plotly_chart(feature_importance_plot(fi_native), use_container_width=True)

# ── Tab 2: Beeswarm ──────────────────────────────────────────────────────────
with tab_bee:
    st.subheader(f"Beeswarm — SHAP distribution for class: **{sel_class_name}**")
    st.caption("Each point is one sample. Position = SHAP value. Color = raw feature value (high=red, low=blue).")

    sv_bee = get_class_shap(shap_vals, sel_class_idx)    # (n, f)

    # Build long-form df for beeswarm approximation with plotly strip
    n_pts = sv_bee.shape[0]
    rows = []
    for fi_idx, fname in enumerate(feature_names):
        feat_raw = shap_sample.iloc[:, fi_idx].values
        feat_ptp = feat_raw.max() - feat_raw.min()
        feat_norm = (feat_raw - feat_raw.min()) / (feat_ptp + 1e-9)
        for i in range(n_pts):
            rows.append({
                "Feature": fname,
                "SHAP Value": sv_bee[i, fi_idx],
                "Feature Value (norm)": float(feat_norm[i]),
                "Raw Feature Value": float(feat_raw[i]),
            })

    bee_df = pd.DataFrame(rows)
    # Sort features by mean |SHAP|
    feat_order = (
        bee_df.groupby("Feature")["SHAP Value"]
        .apply(lambda x: np.abs(x).mean())
        .sort_values(ascending=True)
        .index.tolist()
    )
    fig_bee = px.strip(
        bee_df,
        y="Feature",
        x="SHAP Value",
        color="Feature Value (norm)",
        color_continuous_scale="RdBu_r",
        hover_data=["Raw Feature Value"],
        template="plotly_dark",
        title=f"SHAP Beeswarm — class: {sel_class_name}",
        category_orders={"Feature": feat_order},
        stripmode="overlay",
    )
    fig_bee.update_traces(marker=dict(size=4, opacity=0.5))
    fig_bee.update_layout(
        height=max(350, len(feature_names) * 55),
        coloraxis_colorbar=dict(title="Feature value<br>(normalised)"),
        xaxis_title="SHAP Value (impact on model output)",
    )
    fig_bee.add_vline(x=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig_bee, use_container_width=True)

# ── Tab 3: Waterfall ─────────────────────────────────────────────────────────
with tab_wf:
    st.subheader(f"Waterfall — single prediction · class: **{sel_class_name}**")
    st.caption("Shows how each feature pushes the model output from the base value to the final prediction.")

    sv_wf = get_class_shap(shap_vals, sel_class_idx)    # (n, f)
    n_pts_wf = sv_wf.shape[0]

    idx = st.slider("Sample index", 0, n_pts_wf - 1, 0, key="wf_idx")

    shap_row = sv_wf[idx]                               # (f,)
    feat_row = shap_sample.iloc[idx].values              # (f,)

    wf_df = pd.DataFrame({
        "Feature": feature_names,
        "Raw Value": feat_row,
        "SHAP Value": shap_row,
    }).sort_values("SHAP Value", key=abs, ascending=True)

    bar_colors = ["#e74c3c" if v > 0 else "#3498db" for v in wf_df["SHAP Value"]]

    fig_wf = go.Figure()
    fig_wf.add_trace(go.Bar(
        x=wf_df["SHAP Value"],
        y=[f"{r['Feature']} = {r['Raw Value']:.2f}" for _, r in wf_df.iterrows()],
        orientation="h",
        marker_color=bar_colors,
        hovertemplate="<b>%{y}</b><br>SHAP: %{x:.4f}<extra></extra>",
    ))
    fig_wf.add_vline(x=0, line_color="white", line_width=1)
    fig_wf.update_layout(
        title=f"Waterfall — Sample #{idx} · class '{sel_class_name}'",
        xaxis_title="SHAP Value",
        template="plotly_dark",
        height=max(350, len(feature_names) * 45 + 80),
    )
    st.plotly_chart(fig_wf, use_container_width=True)

    st.markdown("**Sum of SHAP values:** "
                f"`{shap_row.sum():.4f}` — "
                "add this to the base value to get the model log-odds output.")

    # Show raw values for this sample
    sample_info = pd.DataFrame({
        "Feature": feature_names,
        f"Raw Value (sample {idx})": feat_row,
        "SHAP Value": shap_row.round(4),
    })
    st.dataframe(sample_info, use_container_width=True)

# ── Tab 4: Dependence ────────────────────────────────────────────────────────
with tab_dep:
    st.subheader(f"Dependence Plot · class: **{sel_class_name}**")
    st.caption("How one feature's SHAP value changes with its raw value. "
               "Color by a second feature reveals interaction effects.")

    sv_dep = get_class_shap(shap_vals, sel_class_idx)    # (n, f)

    col_l, col_r = st.columns(2)
    with col_l:
        feat_x = st.selectbox("Feature (X axis)", feature_names, key="dep_x")
    with col_r:
        feat_color = st.selectbox("Interaction feature (color)",
                                   [f for f in feature_names if f != feat_x],
                                   key="dep_col")

    fi_x = feature_names.index(feat_x)
    fi_c = feature_names.index(feat_color)

    dep_df = pd.DataFrame({
        feat_x: shap_sample.iloc[:, fi_x].values,
        f"SHAP({feat_x})": sv_dep[:, fi_x],
        feat_color: shap_sample.iloc[:, fi_c].values,
    })

    fig_dep = px.scatter(
        dep_df, x=feat_x, y=f"SHAP({feat_x})", color=feat_color,
        template="plotly_dark",
        title=f"SHAP Dependence: {feat_x} · class '{sel_class_name}'",
        color_continuous_scale="Viridis",
        opacity=0.7,
        hover_data={feat_x: ":.2f", f"SHAP({feat_x})": ":.4f", feat_color: ":.2f"},
    )
    fig_dep.add_hline(y=0, line_dash="dash", line_color="gray", line_width=1)
    fig_dep.update_layout(
        xaxis_title=f"{feat_x}",
        yaxis_title=f"SHAP value for {feat_x}",
        coloraxis_colorbar=dict(title=feat_color),
    )
    st.plotly_chart(fig_dep, use_container_width=True)

    corr = np.corrcoef(dep_df[feat_x].values, dep_df[f"SHAP({feat_x})"].values)[0, 1]
    st.metric(f"Pearson r({feat_x}, SHAP({feat_x}))", f"{corr:.3f}",
              help="Correlation between raw feature value and its SHAP impact")

# ── Tab 5: Raw SHAP ──────────────────────────────────────────────────────────
with tab_raw:
    st.subheader("Raw SHAP Values")

    if is_multiclass:
        raw_cls = st.selectbox("Class", classes, key="raw_cls_sel")
        raw_ci = classes.index(raw_cls)
        sv_raw = get_class_shap(shap_vals, raw_ci)
    else:
        sv_raw = shap_vals

    show_n = st.slider("Show rows", 50, min(500, sv_raw.shape[0]), 100, key="raw_n")
    raw_df = pd.DataFrame(sv_raw[:show_n], columns=feature_names).round(5)
    raw_df.insert(0, "sample_idx", range(show_n))
    st.dataframe(raw_df, use_container_width=True, height=400)

    csv_raw = raw_df.to_csv(index=False).encode()
    st.download_button("⬇️ Download SHAP values CSV", csv_raw, "shap_values.csv", "text/csv")

    with st.expander("SHAP Array Info"):
        st.code(
            f"shap_vals.shape  = {shap_vals.shape}\n"
            f"n_samples        = {shap_vals.shape[0]}\n"
            f"n_features       = {shap_vals.shape[1]}\n"
            f"n_classes        = {shap_vals.shape[2] if is_multiclass else 1}\n"
            f"classes          = {classes}\n"
            f"features         = {feature_names}"
        )
