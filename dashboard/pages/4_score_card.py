"""Page 4 — Score a Card (Interactive Predictions)."""

import json
import streamlit as st
import pandas as pd
from dashboard.data_layer import get_fighter_list, get_fighter_profile, load_model
from dashboard.components.charts import radar_chart, COLORS

import config
from predict.kelly import american_to_decimal, no_vig_probabilities, fractional_kelly, compute_edge


st.header("Score a Card")
st.markdown(
    "<p class='muted'>Upload a fight card or enter fights manually to get predictions</p>",
    unsafe_allow_html=True,
)

# --- Bankroll ---
bankroll = st.slider("Bankroll ($)", min_value=50, max_value=5000, value=300, step=50)

st.divider()

# --- Input Method ---
input_method = st.radio("Input Method", ["Upload JSON", "Manual Entry"], horizontal=True)

fights_to_score = []

if input_method == "Upload JSON":
    uploaded = st.file_uploader("Upload fight card JSON", type="json")
    if uploaded:
        card = json.load(uploaded)
        fights_to_score = card.get("fights", [])
        st.success(f"Loaded {len(fights_to_score)} fights from {card.get('event_name', 'card')}")

else:
    st.markdown("**Add fights to score:**")

    if "manual_fights" not in st.session_state:
        st.session_state.manual_fights = []

    fighters = get_fighter_list()

    with st.form("add_fight"):
        col1, col2 = st.columns(2)
        with col1:
            f1 = st.selectbox("Fighter 1", fighters, index=None, placeholder="Search...", key="f1_input")
        with col2:
            f2 = st.selectbox("Fighter 2", fighters, index=None, placeholder="Search...", key="f2_input")

        col3, col4, col5 = st.columns(3)
        with col3:
            rounds = st.selectbox("Scheduled Rounds", [3, 5], key="rounds_input")
        with col4:
            over_odds = st.number_input("Over Odds (American)", value=-110, key="over_input")
        with col5:
            under_odds = st.number_input("Under Odds (American)", value=-110, key="under_input")

        line = st.selectbox("Line", ["O/U 1.5", "O/U 2.5", "O/U 3.5", "O/U 4.5"], index=1)

        submitted = st.form_submit_button("Add Fight")
        if submitted and f1 and f2:
            st.session_state.manual_fights.append({
                "fighter1": f1, "fighter2": f2,
                "scheduled_rounds": rounds,
                "book_line": line,
                "book_over_odds": int(over_odds),
                "book_under_odds": int(under_odds),
            })

    if st.session_state.manual_fights:
        st.markdown(f"**{len(st.session_state.manual_fights)} fight(s) queued:**")
        for i, f in enumerate(st.session_state.manual_fights):
            st.text(f"  {i+1}. {f['fighter1']} vs {f['fighter2']} — {f['book_line']}")
        if st.button("Clear All"):
            st.session_state.manual_fights = []
            st.rerun()
        fights_to_score = st.session_state.manual_fights

# --- Score Fights ---
if fights_to_score and st.button("Generate Predictions", type="primary"):
    from database.db import get_connection
    from predict.score_card import score_fight

    line_to_target = {
        "O/U 1.5": "over_1_5_rounds",
        "O/U 2.5": "over_2_5_rounds",
        "O/U 3.5": "over_3_5_rounds",
        "O/U 4.5": "over_4_5_rounds",
    }
    models_cache = {}
    conn = get_connection()

    predictions = []
    skipped = []

    for fight in fights_to_score:
        book_line = fight.get("book_line", "O/U 2.5")
        target = line_to_target.get(book_line, "over_2_5_rounds")
        if target not in models_cache:
            models_cache[target] = load_model(target=target)

        pred = score_fight(
            fighter1_name=fight["fighter1"],
            fighter2_name=fight["fighter2"],
            scheduled_rounds=fight.get("scheduled_rounds", 3),
            book_line=book_line,
            book_over_odds=fight.get("book_over_odds"),
            book_under_odds=fight.get("book_under_odds"),
            model_data=models_cache[target],
            conn=conn,
        )

        # Check history threshold
        f1_fights = pred.get("f1_num_fights", 0)
        f2_fights = pred.get("f2_num_fights", 0)
        if f1_fights < config.MIN_FIGHTS_THRESHOLD or f2_fights < config.MIN_FIGHTS_THRESHOLD:
            skipped.append(pred)
        else:
            predictions.append(pred)

    conn.close()

    # --- Skipped Fights ---
    if skipped:
        st.warning(f"Skipped {len(skipped)} fight(s) — insufficient UFC history (< {config.MIN_FIGHTS_THRESHOLD} fights)")
        with st.expander("Show skipped fights"):
            for s in skipped:
                st.text(f"  {s['fight']} ({s.get('f1_num_fights', 0)}/{s.get('f2_num_fights', 0)} fights)")

    # --- Results Table ---
    if predictions:
        st.subheader("Predictions")

        bet_rows = []
        bet_num = 0
        for pred in predictions:
            pred_over = pred.get("pred_over_prob", 0.5)
            book_over_odds = pred.get("book_over_odds")
            book_under_odds = pred.get("book_under_odds")
            # No odds → no bet (avoid a manufactured 50/50 no-vig prior).
            if book_over_odds is None or book_under_odds is None:
                continue
            p_over_nv, p_under_nv = no_vig_probabilities(book_over_odds, book_under_odds)

            over_edge = compute_edge(pred_over, p_over_nv)
            under_edge = compute_edge(1 - pred_over, p_under_nv)

            if over_edge > config.EDGE_THRESHOLD:
                bet_side = "OVER"
                line_val = pred.get("book_line", "O/U 2.5").replace("O/U ", "")
                edge = over_edge
                odds = book_over_odds
                decimal_odds = american_to_decimal(odds)
                kelly = fractional_kelly(pred_over, decimal_odds, config.KELLY_FRACTION)
            elif under_edge > config.EDGE_THRESHOLD:
                bet_side = "UNDER"
                line_val = pred.get("book_line", "O/U 2.5").replace("O/U ", "")
                edge = under_edge
                odds = book_under_odds
                decimal_odds = american_to_decimal(odds)
                kelly = fractional_kelly(1 - pred_over, decimal_odds, config.KELLY_FRACTION)
            else:
                bet_side = "NO BET"
                edge = max(over_edge, under_edge)
                kelly = 0.0
                odds = 0
                line_val = ""

            if bet_side != "NO BET":
                bet_num += 1
                wager = round(kelly * bankroll)
                bet_rows.append({
                    "#": bet_num,
                    "Bet": f"{bet_side} {line_val}",
                    "Fight": pred["fight"],
                    "Odds": f"{odds:+d}",
                    "Edge": f"+{edge:.1%}",
                    "Wager": f"${wager}",
                })

        if bet_rows:
            df = pd.DataFrame(bet_rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

            total_wager = sum(int(r["Wager"].replace("$", "")) for r in bet_rows)
            st.metric("Total Action", f"${total_wager}", delta=f"{total_wager/bankroll:.0%} of bankroll")
        else:
            st.info("No bets meet the edge threshold for this card.")

        # --- Per-Fight Drill-Down ---
        st.divider()
        st.subheader("Fight Breakdown")

        for pred in predictions:
            fight_name = pred["fight"]
            fighters = fight_name.split(" vs ")
            if len(fighters) != 2:
                continue

            with st.expander(f"{fight_name}"):
                f1_profile = get_fighter_profile(fighters[0].strip())
                f2_profile = get_fighter_profile(fighters[1].strip())

                if f1_profile.get("style") and f2_profile.get("style"):
                    st.plotly_chart(
                        radar_chart(
                            f1_profile["style"], f2_profile["style"],
                            fighters[0].strip(), fighters[1].strip(),
                        ),
                        use_container_width=True,
                    )

                col1, col2 = st.columns(2)
                for col, name, profile in [(col1, fighters[0].strip(), f1_profile),
                                           (col2, fighters[1].strip(), f2_profile)]:
                    with col:
                        feats = profile.get("features", {})
                        st.markdown(f"**{name}** ({feats.get('num_fights', 'N/A')} fights)")
                        st.markdown(f"- Finish Rate: {feats.get('finish_rate', 0):.1%}")
                        st.markdown(f"- Decision Rate: {feats.get('decision_rate', 0):.1%}")
                        st.markdown(f"- Sig Str/min: {feats.get('sig_strikes_per_min', 0):.1f}")
                        st.markdown(f"- Absorbed/min: {feats.get('absorbed_per_min', 0):.1f}")
                        st.markdown(f"- TD/15min: {feats.get('takedowns_per_15min', 0):.1f}")
    else:
        st.info("No fights with sufficient history to score.")
