"""
Page 8 · Dimensionality Reduction
PCA, t-SNE clustering of thermal comfort data.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.data_loader import load_merged
from utils.ml_models import (
    compute_pca, compute_tsne, BASE_FEATURES, EXTENDED_FEATURES, prepare_features,
)
from utils.visualization import embedding_plot

st.set_page_config(page_title="Dimensionality Reduction", page_icon="📐", layout="wide")
st.title("📐 Dimensionality Reduction & Clustering")
st.caption("PCA · t-SNE · K-Means Clustering")

with st.spinner("Loading…"):
    df = load_merged()

with st.sidebar:
    st.header("Options")
    feat_set = st.radio("Feature set", ["Base", "Extended"])
    features = BASE_FEATURES if feat_set == "Base" else EXTENDED_FEATURES
    features = [f for f in features if f in df.columns]

    color_by = st.selectbox("Color points by",
                             ["thermal_sensation_class", "cooling_type", "building_type",
                              "region", "cluster", "season"])
    max_rows = st.number_input("Max rows", 1000, 50000, 10000, step=1000)
    perplexity = st.slider("t-SNE perplexity", 5, 100, 30)
    n_clusters = st.slider("K-Means clusters", 2, 12, 5)

    bt_opts = sorted(df["building_type"].dropna().unique()) if "building_type" in df.columns else []
    ct_opts = sorted(df["cooling_type"].dropna().unique()) if "cooling_type" in df.columns else []
    sel_bt = st.multiselect("Building type", bt_opts, default=bt_opts)
    sel_ct = st.multiselect("Cooling type",  ct_opts, default=ct_opts)

mask = pd.Series(True, index=df.index)
if sel_bt and "building_type" in df.columns: mask &= df["building_type"].isin(sel_bt)
if sel_ct and "cooling_type"  in df.columns: mask &= df["cooling_type"].isin(sel_ct)
sub = df[mask].copy()
if len(sub) > max_rows:
    sub = sub.sample(max_rows, random_state=42)

st.info(f"Working with **{len(sub):,}** records · {len(features)} features")

if st.button("🚀 Run Dimensionality Reduction", type="primary"):
    X = prepare_features(sub, features)

    with st.spinner("Computing PCA…"):
        pca_df, pca_obj, scaler = compute_pca(X, n_components=3)

    with st.spinner("Computing t-SNE (this can take ~30 sec)…"):
        tsne_df = compute_tsne(X, perplexity=perplexity, max_samples=min(max_rows, 3000))

    with st.spinner("K-Means clustering…"):
        Xs = scaler.transform(X.fillna(X.median()))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(Xs)
        sub = sub.copy()
        sub["cluster"] = cluster_labels.astype(str)

    # Add thermal sensation class
    def _ts_class(v):
        if pd.isna(v): return "Unknown"
        if v < -0.5: return "Cool"
        if v > 0.5: return "Warm"
        return "Neutral"
    sub["thermal_sensation_class"] = sub["thermal_sensation"].apply(_ts_class)

    st.session_state["dr_pca"] = pca_df
    st.session_state["dr_tsne"] = tsne_df
    st.session_state["dr_sub"] = sub
    st.session_state["dr_pca_obj"] = pca_obj
    st.success("✅ Done!")

# ── Display results ───────────────────────────────────────────────────────────
if "dr_pca" in st.session_state:
    pca_df = st.session_state["dr_pca"]
    tsne_df = st.session_state["dr_tsne"]
    sub = st.session_state["dr_sub"]
    pca_obj = st.session_state["dr_pca_obj"]

    tabs = st.tabs(["📉 PCA", "🌀 t-SNE", "🔵 Clustering", "📊 Variance", "📋 Cluster Stats"])

    # ── PCA ───────────────────────────────────────────────────────────────────
    with tabs[0]:
        st.subheader("PCA — 2D Projection")
        color_col = color_by if color_by in sub.columns else "cooling_type"
        plot_pca = pca_df[["PC1", "PC2"]].copy()
        plot_pca[color_col] = sub[color_col].values[:len(plot_pca)] if color_col in sub.columns else "Unknown"
        st.plotly_chart(
            px.scatter(plot_pca, x="PC1", y="PC2", color=color_col,
                       opacity=0.5, title="PCA — PC1 vs PC2",
                       template="plotly_dark"),
            use_container_width=True,
        )

        st.subheader("PCA — 3D Projection")
        if "PC3" in pca_df.columns:
            plot_pca3 = pca_df[["PC1", "PC2", "PC3"]].copy()
            plot_pca3[color_col] = sub[color_col].values[:len(plot_pca3)] if color_col in sub.columns else "Unknown"
            st.plotly_chart(
                px.scatter_3d(plot_pca3, x="PC1", y="PC2", z="PC3", color=color_col,
                               opacity=0.4, title="PCA — 3D",
                               template="plotly_dark"),
                use_container_width=True,
            )

    # ── t-SNE ─────────────────────────────────────────────────────────────────
    with tabs[1]:
        st.subheader("t-SNE — 2D Embedding")
        color_col = color_by if color_by in sub.columns else "cooling_type"
        # Match t-SNE indices to sub
        tsne_aligned = tsne_df.copy()
        if color_col in sub.columns:
            tsne_aligned[color_col] = sub.loc[tsne_df.index, color_col].values if hasattr(tsne_df, "index") else "Unknown"
        else:
            tsne_aligned[color_col] = "Unknown"
        st.plotly_chart(
            px.scatter(tsne_aligned, x="TSNE1", y="TSNE2", color=color_col,
                       opacity=0.5, title="t-SNE Embedding",
                       template="plotly_dark"),
            use_container_width=True,
        )

    # ── Clustering ────────────────────────────────────────────────────────────
    with tabs[2]:
        st.subheader(f"K-Means Clustering (k={n_clusters})")
        plot_pca_cl = pca_df[["PC1", "PC2"]].copy()
        plot_pca_cl["cluster"] = sub["cluster"].values[:len(plot_pca_cl)]
        st.plotly_chart(
            px.scatter(plot_pca_cl, x="PC1", y="PC2", color="cluster",
                       opacity=0.5, title="K-Means Clusters on PCA Space",
                       template="plotly_dark"),
            use_container_width=True,
        )

    # ── Variance ──────────────────────────────────────────────────────────────
    with tabs[3]:
        st.subheader("Explained Variance per Principal Component")
        ev = pca_obj.explained_variance_ratio_
        ev_df = pd.DataFrame({
            "Component": [f"PC{i+1}" for i in range(len(ev))],
            "Explained Variance (%)": ev * 100,
            "Cumulative (%)": np.cumsum(ev) * 100,
        })
        st.plotly_chart(
            px.bar(ev_df, x="Component", y="Explained Variance (%)",
                   title="PCA Explained Variance", template="plotly_dark",
                   color="Explained Variance (%)", color_continuous_scale="Viridis"),
            use_container_width=True,
        )
        st.dataframe(ev_df.round(2), use_container_width=True)

    # ── Cluster stats ─────────────────────────────────────────────────────────
    with tabs[4]:
        st.subheader("Cluster Statistics")
        if "cluster" in sub.columns:
            num_cols = [c for c in ["ta", "rh", "vel", "met", "clo", "thermal_sensation", "pmv", "t_out"]
                        if c in sub.columns]
            cluster_stats = sub.groupby("cluster")[num_cols].mean().round(3)
            st.dataframe(cluster_stats, use_container_width=True)

            st.subheader("Cluster Composition — Cooling Type")
            if "cooling_type" in sub.columns:
                comp = sub.groupby(["cluster", "cooling_type"]).size().reset_index(name="count")
                st.plotly_chart(
                    px.bar(comp, x="cluster", y="count", color="cooling_type",
                           barmode="stack", title="Cluster Composition by Cooling Type",
                           template="plotly_dark"),
                    use_container_width=True,
                )
else:
    st.info("👆 Click **Run Dimensionality Reduction** to start analysis.")
    st.markdown(
        """
        ### Methods

        | Method | Description |
        |--------|-------------|
        | **PCA** | Linear projection preserving maximum variance, 2D & 3D views |
        | **t-SNE** | Non-linear embedding that reveals local structure and clustering |
        | **K-Means** | Unsupervised partitioning into k clusters |

        Useful for identifying:
        - Natural groupings of thermal comfort conditions
        - Outlier buildings or occupants
        - Separability of comfort classes in feature space
        """
    )
