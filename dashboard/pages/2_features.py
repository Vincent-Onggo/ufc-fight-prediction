"""Page 2 — Feature Engineering."""

import streamlit as st
from dashboard.data_layer import get_fighter_list, get_fighter_profile
from dashboard.components.charts import radar_chart, COLORS

st.header("Feature Engineering")
st.markdown(
    "<p class='muted'>126 features per fight with strict temporal filtering — no data leakage</p>",
    unsafe_allow_html=True,
)

# --- Temporal Filtering Explainer ---
st.subheader("Temporal Filtering (No Data Leakage)")

st.markdown("""
The **core invariant** of this system: every feature for Fight N uses **only** data from fights
that occurred **before** Fight N. This prevents information from the future leaking into training data.
""")

st.markdown("""
```
Timeline:  Fight 1    Fight 2    Fight 3    Fight 4    Fight 5    ...
              |          |          |          |          |
Features      |    Uses: |    Uses: |    Uses: |    Uses: |
for Fight 5:  |  Fight 1 |  Fight 2 |  Fight 3 |  Fight 4 |  <-- NEVER Fight 5+
              ▼          ▼          ▼          ▼          ▼
           [included] [included] [included] [included] [PREDICT]
```
""")

col1, col2 = st.columns(2)
with col1:
    st.markdown("""
    **Walk-Forward Cross-Validation**
    - 4 expanding-window folds
    - Train cutoff advances each fold
    - Mimics real-world deployment
    - No random shuffling of time series
    """)
with col2:
    st.markdown("""
    **Recency Weighting**
    - Last 5 fights weighted: `[0.40, 0.25, 0.15, 0.10, 0.10]`
    - Most recent fight gets 4x the weight of the oldest
    - Captures fighter trajectory (improving vs declining)
    """)

st.divider()

# --- Feature Categories ---
st.subheader("Feature Categories")

tab1, tab2, tab3, tab4 = st.tabs([
    "Fighter Stats (67)", "Fight Context (15)", "Style Vector (39)", "Cardio (5)",
])

with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        **Duration & Outcome**
        - `avg_fight_duration` — mean fight time
        - `median_fight_duration` — median fight time
        - `time_variance` — consistency
        - `finish_rate` — KO/SUB win rate
        - `ko_finish_rate` / `sub_finish_rate`
        - `decision_rate` — how often goes to judges
        - `early_finish_rate` — R1 finish rate
        - `been_finished_rate` — vulnerability
        """)
    with col_b:
        st.markdown("""
        **Striking & Grappling**
        - `sig_strikes_per_min` — offensive output
        - `sig_strike_accuracy` — precision
        - `absorbed_per_min` — damage taken
        - `takedowns_per_15min` — wrestling rate
        - `takedown_accuracy` / `takedown_defense`
        - `sub_attempts_per_15min` — submission rate
        - `control_time_per_fight` — mat control

        **Context**: `age`, `num_fights`, `days_since_last_fight`
        """)

with tab2:
    st.markdown("""
    | Feature | Description |
    |---------|-------------|
    | `combined_finish_rate` | Average of both fighters' finish rates |
    | `finish_rate_differential` | Difference in finish rates |
    | `reach_differential` | Reach advantage (inches) |
    | `age_differential` / `avg_age` | Age matchup |
    | `stance_matchup` | Orthodox/Southpaw encoding |
    | `weight_class_encoded` | Ordinal weight class |
    | `scheduled_rounds` | 3 or 5 rounds |
    | `is_title_fight` / `is_main_event` | Fight importance |
    | `is_small_cage` | Apex vs arena |
    | `referee_*` | Ref's avg duration, stoppage rate, decision rate |
    """)

with tab3:
    st.markdown("""
    **13-dimensional style vector** per fighter (K-Means clustered into 8 archetypes):

    `striking_rate` \u2022 `striking_accuracy` \u2022 `head_pct` \u2022 `body_pct` \u2022 `leg_pct`
    \u2022 `distance_pct` \u2022 `clinch_pct` \u2022 `ground_pct` \u2022 `td_rate` \u2022 `td_accuracy`
    \u2022 `sub_rate` \u2022 `ctrl_per_fight` \u2022 `kd_rate`

    **Per fight**: F1 style (13) + F2 style (13) + differentials (13) = **39 features**

    **Archetypes**: Pressure Boxer \u2022 Counter Striker \u2022 Volume Striker \u2022
    Wrestling-Heavy \u2022 Grappler/Sub Artist \u2022 Wrestler-Boxer \u2022 Brawler/Finisher \u2022 Point Fighter
    """)

with tab4:
    st.markdown("""
    **Cardio Index** (0-100 composite score from round-over-round performance decay):

    | Component | Weight | Measures |
    |-----------|--------|----------|
    | Striking Decay | 40% | R3/R1 striking output ratio |
    | Accuracy Decay | 20% | R3/R1 accuracy change |
    | Absorption Spike | 20% | R3/R1 damage taken increase |
    | TD Decay | 20% | R3/R1 takedown rate change |

    **Per fight**: `f1_cardio_index`, `f2_cardio_index`, `cardio_differential`,
    `avg_cardio`, `cardio_mismatch`
    """)

st.divider()

# --- Fighter Style Explorer ---
st.subheader("Fighter Style Explorer")
st.markdown("Select two fighters to compare their style vectors.")

fighters = get_fighter_list()

col1, col2 = st.columns(2)
with col1:
    f1_name = st.selectbox("Fighter 1", fighters, index=None, placeholder="Search fighter...")
with col2:
    f2_name = st.selectbox("Fighter 2", fighters, index=None, placeholder="Search fighter...")

if f1_name and f2_name:
    f1_profile = get_fighter_profile(f1_name)
    f2_profile = get_fighter_profile(f2_name)

    if f1_profile.get("style") and f2_profile.get("style"):
        st.plotly_chart(
            radar_chart(f1_profile["style"], f2_profile["style"], f1_name, f2_name),
            use_container_width=True,
        )

        # Stats comparison
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**{f1_name}**")
            feats = f1_profile.get("features", {})
            st.markdown(f"- Fights: {feats.get('num_fights', 'N/A')}")
            st.markdown(f"- Finish Rate: {feats.get('finish_rate', 0):.1%}")
            st.markdown(f"- Sig Str/min: {feats.get('sig_strikes_per_min', 0):.1f}")
            st.markdown(f"- TD/15min: {feats.get('takedowns_per_15min', 0):.1f}")
            if f1_profile.get("cardio_index") is not None:
                st.markdown(f"- Cardio Index: {f1_profile['cardio_index']:.0f}/100")

        with col_b:
            st.markdown(f"**{f2_name}**")
            feats = f2_profile.get("features", {})
            st.markdown(f"- Fights: {feats.get('num_fights', 'N/A')}")
            st.markdown(f"- Finish Rate: {feats.get('finish_rate', 0):.1%}")
            st.markdown(f"- Sig Str/min: {feats.get('sig_strikes_per_min', 0):.1f}")
            st.markdown(f"- TD/15min: {feats.get('takedowns_per_15min', 0):.1f}")
            if f2_profile.get("cardio_index") is not None:
                st.markdown(f"- Cardio Index: {f2_profile['cardio_index']:.0f}/100")
    else:
        st.warning("Style data not available for one or both fighters.")
elif f1_name or f2_name:
    name = f1_name or f2_name
    profile = get_fighter_profile(name)
    if profile.get("features"):
        feats = profile["features"]
        st.markdown(f"**{name}** — {feats.get('num_fights', 0)} UFC fights")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Finish Rate", f"{feats.get('finish_rate', 0):.1%}")
        col_b.metric("Sig Str/min", f"{feats.get('sig_strikes_per_min', 0):.1f}")
        col_c.metric("TD/15min", f"{feats.get('takedowns_per_15min', 0):.1f}")
