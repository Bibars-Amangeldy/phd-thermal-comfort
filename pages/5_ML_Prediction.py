"""
Page 5 · ML Prediction
Train/evaluate Random Forest, XGBoost, LightGBM, MLP, Stacking Ensemble.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.data_loader import load_merged
from utils.ml_models import (
    train_evaluate, feature_importance_df, BASE_FEATURES, EXTENDED_FEATURES,
    TARGET_TS_CAT, make_ts_class, prepare_features,
)
from utils.visualization import confusion_matrix_plot, feature_importance_plot

st.set_page_config(page_title="ML Prediction", page_icon="🤖", layout="wide")
st.title("🤖 ML Thermal Comfort Prediction")
st.caption("Random Forest · XGBoost · LightGBM · MLP · Stacking Ensemble")

with st.spinner("Loading dataset…"):
    df = load_merged()

# ── Sidebar config ────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Training Options")
    feat_set = st.radio("Feature set", ["Base (6 features)", "Extended (14 features)"])
    features = BASE_FEATURES if feat_set.startswith("Base") else EXTENDED_FEATURES
    features = [f for f in features if f in df.columns]

    test_size = st.slider("Test set size (%)", 10, 40, 20) / 100
    model_opts = ["Random Forest", "XGBoost", "LightGBM", "MLP", "Stacking Ensemble"]
    sel_models = st.multiselect("Models to train", model_opts,
                                 default=["Random Forest", "XGBoost", "LightGBM"])

    # Filters
    st.divider()
    st.header("Data Filters")
    bt_opts = sorted(df["building_type"].dropna().unique()) if "building_type" in df.columns else []
    ct_opts = sorted(df["cooling_type"].dropna().unique()) if "cooling_type" in df.columns else []
    sel_bt = st.multiselect("Building type", bt_opts, default=bt_opts)
    sel_ct = st.multiselect("Cooling type",  ct_opts, default=ct_opts)
    max_rows = st.number_input("Max rows (speed)", 1000, 80000, 30000, step=1000)

mask = pd.Series(True, index=df.index)
if sel_bt and "building_type" in df.columns: mask &= df["building_type"].isin(sel_bt)
if sel_ct and "cooling_type"  in df.columns: mask &= df["cooling_type"].isin(sel_ct)
sub = df[mask].dropna(subset=["thermal_sensation"]).copy()
if len(sub) > max_rows:
    sub = sub.sample(max_rows, random_state=42)

st.info(f"Training on **{len(sub):,}** records · {len(features)} features")
st.write("**Features used:**", ", ".join(f"`{f}`" for f in features))

# ── Train button ──────────────────────────────────────────────────────────────
if st.button("🚀 Train & Evaluate Models", type="primary"):
    if not sel_models:
        st.warning("Select at least one model.")
        st.stop()

    with st.spinner("Training models… this may take 1–2 minutes"):
        results = train_evaluate(
            sub, features=features, target=TARGET_TS_CAT,
            test_size=test_size, selected_models=sel_models,
        )
    st.session_state["ml_results"] = results
    st.session_state["ml_features"] = features
    st.success("✅ Training complete!")

# ── Display results ───────────────────────────────────────────────────────────
if "ml_results" in st.session_state:
    results = st.session_state["ml_results"]
    features_used = st.session_state.get("ml_features", features)

    # ── Summary leaderboard
    st.subheader("📊 Model Leaderboard")
    rows = []
    for name, res in results.items():
        if "error" in res:
            rows.append({"Model": name, "Accuracy": np.nan, "F1-macro": np.nan, "Status": f"❌ {res['error'][:60]}"})
        else:
            rows.append({
                "Model": name,
                "Accuracy": f"{res['accuracy']*100:.2f}%",
                "F1-macro": f"{res['f1_macro']:.4f}",
                "Test N": len(res["y_test"]),
                "Status": "✅",
            })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── Accuracy comparison bar chart
    acc_rows = [{"Model": n, "Accuracy": r.get("accuracy", 0) * 100}
                for n, r in results.items() if "accuracy" in r]
    if acc_rows:
        st.plotly_chart(
            px.bar(pd.DataFrame(acc_rows), x="Model", y="Accuracy",
                   title="Model Accuracy Comparison (%)",
                   template="plotly_dark", color="Accuracy",
                   color_continuous_scale="Viridis",
                   text_auto=".1f"),
            use_container_width=True,
        )

    # ── Per-model detail tabs
    valid_models = [n for n, r in results.items() if "error" not in r]
    if valid_models:
        model_tabs = st.tabs(valid_models)
        for tab, name in zip(model_tabs, valid_models):
            res = results[name]
            with tab:
                c1, c2, c3 = st.columns(3)
                c1.metric("Accuracy", f"{res['accuracy']*100:.2f}%")
                c2.metric("F1-macro", f"{res['f1_macro']:.4f}")
                c3.metric("Test samples", len(res["y_test"]))

                col_left, col_right = st.columns(2)
                with col_left:
                    st.subheader("Confusion Matrix")
                    labels = list(res["classes"]) if res["classes"] is not None else []
                    cm_labels = [str(l) for l in labels]
                    st.plotly_chart(
                        confusion_matrix_plot(res["confusion_matrix"], cm_labels, f"{name} — Confusion Matrix"),
                        use_container_width=True,
                    )
                with col_right:
                    st.subheader("Feature Importance")
                    fi = feature_importance_df(res["model"], features_used)
                    if not fi.empty:
                        st.plotly_chart(feature_importance_plot(fi), use_container_width=True)
                    else:
                        st.info("Feature importance not available for this model type.")

                st.subheader("Classification Report")
                if "report" in res:
                    report_df = pd.DataFrame(res["report"]).T.round(3)
                    st.dataframe(report_df, use_container_width=True)
else:
    st.info("👆 Configure options in the sidebar and click **Train & Evaluate Models**.")
    st.markdown(
        """
        ### What's included?

        | Model | Description |
        |-------|-------------|
        | **Random Forest** | 300 trees, max_depth=12, robust baseline |
        | **XGBoost** | Gradient boosting, learning_rate=0.05, 300 estimators |
        | **LightGBM** | Fast GBDT, num_leaves=63, very fast on large data |
        | **MLP** | 3-layer neural network (256→128→64) with early stopping |
        | **Stacking Ensemble** | RF + XGBoost + LightGBM stacked with Logistic Regression meta-learner |

        **Target**: 3-class thermal comfort prediction (Cool / Neutral / Warm)
        """
    )
