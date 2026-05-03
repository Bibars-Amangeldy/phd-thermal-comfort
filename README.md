# 🌡️ Thermal Comfort PhD Research Platform

A comprehensive, production-ready research platform built on the **ASHRAE Global Thermal Comfort Database II (v2.1.0)** — the world's largest open thermal comfort field study dataset.

## Dataset

**109,033 records · 809 buildings · 29 countries · 6 climate zones**

Data loaded directly from the official ASHRAE GitHub repository:
- [CenterForTheBuiltEnvironment/ashrae-db-II](https://github.com/CenterForTheBuiltEnvironment/ashrae-db-II)

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Launch the platform
streamlit run app.py
```

Open http://localhost:8501

## Platform Modules

| Page | Description |
|------|-------------|
| 📋 **1 · Data Explorer** | Browse, filter, export the full dataset |
| 📊 **2 · EDA** | Distributions, correlations, missing-data heatmaps |
| 🌡️ **3 · Thermal Comfort** | PMV/PPD compliance, SET, ASHRAE 55 / ISO 7730 |
| 🏔️ **4 · Adaptive Comfort** | Neutral temperature regression, ASHRAE 55 ACM |
| 🤖 **5 · ML Prediction** | 5 SOTA models with full evaluation metrics |
| 🔍 **6 · XAI & SHAP** | SHAP waterfall, beeswarm, dependence plots |
| 🗺️ **7 · Geographic Analysis** | World map, choropleth, climate-zone analysis |
| 📐 **8 · Dimensionality Reduction** | PCA, t-SNE, K-Means clustering |

## ML/AI Methods

| Model | Details |
|-------|---------|
| **Random Forest** | 300 trees, max_depth=12, min_samples_leaf=2 |
| **XGBoost** | 300 estimators, lr=0.05, subsample=0.8 |
| **LightGBM** | 300 estimators, num_leaves=63, fast GBDT |
| **MLP** | 3-layer network (256→128→64), early stopping |
| **Stacking Ensemble** | RF + XGBoost + LightGBM → Logistic Regression |
| **SHAP** | Model-agnostic explanation for tree models |
| **PCA** | Linear dimensionality reduction (2D + 3D) |
| **t-SNE** | Non-linear manifold embedding |
| **K-Means** | Unsupervised clustering (configurable k) |

## Project Structure

```
copilot1/
├── app.py                          # Main Streamlit entry point
├── requirements.txt
├── test_platform.py                # Integration tests
├── pages/
│   ├── 1_Data_Explorer.py
│   ├── 2_EDA.py
│   ├── 3_Thermal_Comfort.py
│   ├── 4_Adaptive_Comfort.py
│   ├── 5_ML_Prediction.py
│   ├── 6_XAI_SHAP.py
│   ├── 7_Geographic_Analysis.py
│   └── 8_Dimensionality_Reduction.py
├── utils/
│   ├── data_loader.py              # Dataset I/O + caching
│   ├── thermal_comfort.py          # PMV/PPD, adaptive comfort
│   ├── ml_models.py                # All ML/AI pipelines
│   └── visualization.py           # Plotly chart helpers
├── data/                           # Local cache (auto-populated)
└── .streamlit/config.toml          # Dark-theme config
```

## References

1. Földváry Ličina et al. (2018). Development of the ASHRAE Global Thermal Comfort Database II. *Building and Environment*, 142, 502–512.
2. Tartarini et al. — ASHRAE DB-II v2.1 update.
3. Harvard T.H. Chan School of Public Health — Baseline IAQ study.
4. Canada National IAQ Study (2024).
