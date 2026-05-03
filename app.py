"""
PhD Thermal Comfort Research Platform
Built on the ASHRAE Global Thermal Comfort Database II (v2.1.0)
"""
import streamlit as st

st.set_page_config(
    page_title="Thermal Comfort PhD Platform",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar: global filter state ──────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/0/06/ASHRAE_Logo.svg/320px-ASHRAE_Logo.svg.png",
        width=160,
    )
    st.markdown("## 🌡️ Thermal Comfort\n### PhD Research Platform")
    st.caption("ASHRAE Global Thermal Comfort Database II · v2.1.0")
    st.divider()
    st.info(
        "Navigate using the **Pages** menu on the left.  \n"
        "Data is streamed directly from the official GitHub repository and cached locally."
    )
    st.divider()
    st.markdown("**Key References**")
    st.caption(
        "Földváry Ličina et al. (2018). *Development of the ASHRAE Global Thermal Comfort "
        "Database II.* Building and Environment, 142, 502–512."
    )
    st.caption(
        "Tartarini et al. — ASHRAE DB-II v2.1 update.  \n"
        "Harvard T.H. Chan School of Public Health — Baseline IAQ study.  \n"
        "Canada National IAQ Study (2024)."
    )

# ── Landing page ──────────────────────────────────────────────────────────────
st.title("🌡️ Thermal Comfort PhD Research Platform")
st.markdown(
    """
    Welcome to a **state-of-the-art interactive research platform** built on the
    [ASHRAE Global Thermal Comfort Database II](https://github.com/CenterForTheBuiltEnvironment/ashrae-db-II)
    — the world's largest open thermal comfort field study dataset (~80,000 records across 6 continents).

    ---
    """
)

col1, col2, col3 = st.columns(3)
col1.metric("📊 Records", "~80,000", "from 30+ countries")
col2.metric("🏢 Buildings", "~1,500", "office, residential, classroom")
col3.metric("🌍 Countries", "30+", "6 climate zones")

st.markdown("---")

st.markdown(
    """
    ### Platform Modules

    | Page | Description |
    |------|-------------|
    | 📋 **1 · Data Explorer** | Browse raw data, apply filters, export subsets |
    | 📊 **2 · EDA** | Distributions, correlations, missing-data analysis |
    | 🌡️ **3 · Thermal Comfort** | PMV/PPD, SET, comfort compliance maps |
    | 🏔️ **4 · Adaptive Comfort** | ASHRAE 55 adaptive model, neutral temperatures |
    | 🤖 **5 · ML Prediction** | RF · XGBoost · LightGBM · MLP · Stacking Ensemble |
    | 🔍 **6 · XAI & SHAP** | SHAP waterfall, beeswarm, dependence plots |
    | 🗺️ **7 · Geographic Analysis** | World map, climate-zone breakdowns |
    | 📐 **8 · Dimensionality Reduction** | PCA, t-SNE clustering |

    ---

    ### Data Source

    The **ASHRAE Global Thermal Comfort Database II** combines objective indoor measurements
    with "right-here-right-now" subjective thermal comfort evaluations by building occupants
    worldwide.  The database supports research into:

    - **Adaptive thermal comfort** and the influence of climate
    - **Occupant behaviour** (clothing adjustments, window/blind use)
    - **Building performance** across cooling strategies (AC / Mixed Mode / NV)
    - **Personal comfort models** using machine learning

    Data is loaded directly from the official GitHub repository and cached locally for speed.
    """
)
