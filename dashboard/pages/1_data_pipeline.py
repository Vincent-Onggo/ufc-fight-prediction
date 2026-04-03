"""Page 1 — Data Pipeline Overview."""

import streamlit as st
from dashboard.data_layer import (
    get_db_stats, get_fights_per_year, get_weight_class_distribution,
    get_finish_method_distribution,
)
from dashboard.components.charts import (
    fights_over_time, weight_class_chart, finish_method_chart, COLORS,
)

st.header("Data Pipeline")
st.markdown(
    "<p class='muted'>End-to-end data collection, storage, and feature engineering pipeline</p>",
    unsafe_allow_html=True,
)

# --- Database Stats ---
stats = get_db_stats()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Fights", f"{stats['total_fights']:,}")
col2.metric("Total Fighters", f"{stats['total_fighters']:,}")
col3.metric("Total Events", f"{stats['total_events']:,}")
col4.metric("Round Stats", f"{stats['total_round_stats']:,}")

st.caption(f"Date range: {stats['date_range_start']} to {stats['date_range_end']}")

st.divider()

# --- Pipeline Architecture ---
st.subheader("Pipeline Architecture")
st.markdown("""
```
UFCStats.com  ──scraper──▶  SQLite DB  ──features──▶  Feature Matrix  ──models──▶  Predictions
   (web)        (Python)     (8,500+     (temporal      (126 features     (XGBoost    (Over/Under
                              fights)    filtering)      per fight)       LightGBM)    + Kelly)
```
""")

col_left, col_right = st.columns(2)

with col_left:
    st.markdown("""
    **Data Collection**
    - Automated scraper for UFCStats.com
    - Incremental updates (only new events)
    - Per-round granular statistics
    - Fighter biometrics (height, reach, stance)
    """)

with col_right:
    st.markdown("""
    **Key Design Principles**
    - Strict temporal filtering (no data leakage)
    - Walk-forward cross-validation
    - Recency-weighted fighter stats
    - Weight-class-specific imputation
    """)

st.divider()

# --- Charts ---
col_a, col_b = st.columns(2)

with col_a:
    yearly = get_fights_per_year()
    if not yearly.empty:
        st.plotly_chart(fights_over_time(yearly), use_container_width=True)

with col_b:
    methods = get_finish_method_distribution()
    if not methods.empty:
        st.plotly_chart(finish_method_chart(methods), use_container_width=True)

wc = get_weight_class_distribution()
if not wc.empty:
    st.plotly_chart(weight_class_chart(wc), use_container_width=True)
