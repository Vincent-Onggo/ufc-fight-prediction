"""UFC Fight Duration Prediction Dashboard — Main entry point."""

import os
import sys

import streamlit as st

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

st.set_page_config(
    page_title="UFC Prediction Model",
    page_icon="\U0001f94a",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom dark theme CSS
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #0e1117;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #1a1d23;
        border: 1px solid #2d333b;
        border-radius: 8px;
        padding: 16px;
    }
    [data-testid="stMetricValue"] {
        color: #e63946;
        font-weight: 700;
    }
    [data-testid="stMetricLabel"] {
        color: #8b949e;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #2d333b;
    }

    /* Headers */
    h1, h2, h3 {
        color: #f0f6fc !important;
    }

    /* Tables */
    .stDataFrame {
        border: 1px solid #2d333b;
        border-radius: 8px;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1a1d23;
        border-radius: 6px;
        padding: 8px 16px;
        color: #8b949e;
    }
    .stTabs [aria-selected="true"] {
        background-color: #e63946 !important;
        color: white !important;
    }

    /* Dividers */
    hr {
        border-color: #2d333b;
    }

    /* Custom accent */
    .accent { color: #e63946; }
    .gold { color: #f5a623; }
    .muted { color: #8b949e; }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## UFC Prediction Model")
    st.markdown(
        "<p class='muted'>ML-powered fight duration prediction "
        "and betting recommendation system</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown("### About")
    st.markdown(
        "This dashboard showcases an end-to-end ML pipeline that:\n"
        "- Scrapes **8,500+** historical UFC fights\n"
        "- Engineers **126 features** with strict temporal filtering\n"
        "- Trains calibrated **XGBoost/LightGBM** classifiers\n"
        "- Generates **Kelly-sized** betting recommendations"
    )
    st.divider()

    st.markdown("### Tech Stack")
    st.markdown(
        "Python \u2022 SQLite \u2022 XGBoost \u2022 LightGBM \u2022 "
        "scikit-learn \u2022 Optuna \u2022 SHAP \u2022 Streamlit"
    )

# Pages
data_pipeline = st.Page("pages/1_data_pipeline.py", title="Data Pipeline", icon="\U0001f4ca")
features = st.Page("pages/2_features.py", title="Feature Engineering", icon="\u2699\ufe0f")
model_eval = st.Page("pages/3_model_eval.py", title="Model Evaluation", icon="\U0001f3af")
score_card = st.Page("pages/4_score_card.py", title="Score a Card", icon="\U0001f4b0")
backtest = st.Page("pages/5_backtest.py", title="Betting Backtest", icon="\U0001f4c8")

pg = st.navigation([data_pipeline, features, model_eval, score_card, backtest])
pg.run()
