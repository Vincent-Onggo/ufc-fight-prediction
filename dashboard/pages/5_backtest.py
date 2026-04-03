"""Page 5 — Betting Backtest."""

import streamlit as st
import pandas as pd
from dashboard.data_layer import get_backtest_data
from dashboard.components.charts import equity_curve, COLORS

st.header("Betting Backtest")
st.markdown(
    "<p class='muted'>Simulated Kelly-sized betting on held-out test data (post-2024)</p>",
    unsafe_allow_html=True,
)

# --- Controls ---
col1, col2 = st.columns(2)
with col1:
    target = st.selectbox(
        "Target",
        ["over_2_5_rounds", "over_1_5_rounds", "over_3_5_rounds", "over_4_5_rounds"],
        format_func=lambda x: x.replace("_", " ").replace("over", "Over").title(),
    )
with col2:
    model_type = st.selectbox("Model", ["xgboost", "lightgbm"], format_func=str.upper)

st.divider()

# --- Run Backtest ---
with st.spinner("Running backtest simulation..."):
    try:
        backtest = get_backtest_data(target=target, model_type=model_type)
    except FileNotFoundError:
        st.error(f"Model not found for {target} ({model_type}). Train it first.")
        st.stop()

results = backtest["results"]
initial = backtest["initial_bankroll"]

# --- Odds Source Info ---
odds_source = backtest.get("odds_source", "even_money_baseline")
odds_coverage = backtest.get("odds_coverage", 0)
odds_total = backtest.get("odds_total", 0)

if odds_source == "sportsbook":
    st.success(
        f"Using **real sportsbook odds** for {odds_coverage}/{odds_total} "
        f"test fights ({odds_coverage/max(odds_total,1)*100:.0f}% coverage). "
        f"Fights without odds are skipped."
    )
else:
    st.warning(
        "Using **even-money baseline** (no sportsbook odds in database). "
        "Import real odds with `python -m database.import_odds --csv <file>` for accurate backtesting."
    )

# --- Equity Curve ---
st.subheader("Equity Curve")
st.plotly_chart(equity_curve(results, initial), use_container_width=True)

st.divider()

# --- Summary Table ---
st.subheader("Backtest Summary")

summary_rows = []
for threshold, data in sorted(results.items()):
    summary_rows.append({
        "Edge Threshold": f"{threshold:.0%}",
        "Total Bets": data["total_bets"],
        "Wins": data["wins"],
        "Win Rate": f"{data['win_rate']:.1f}%",
        "Total Wagered": f"${data['total_wagered']:,.0f}",
        "Final Bankroll": f"${data['final_bankroll']:,.0f}",
        "Profit": f"${data['profit']:,.0f}",
        "ROI": f"{data['roi']:.1f}%",
        "Max Drawdown": f"{data['max_drawdown']:.1f}%",
    })

summary_df = pd.DataFrame(summary_rows)
st.dataframe(summary_df, use_container_width=True, hide_index=True)

# Highlight best ROI
best = max(results.items(), key=lambda x: x[1]["roi"])
st.metric(
    f"Best ROI (Edge > {best[0]:.0%})",
    f"{best[1]['roi']:.1f}%",
    delta=f"${best[1]['profit']:,.0f} profit on {best[1]['total_bets']} bets",
)

# ROI warning
for threshold, data in results.items():
    if data["roi"] > 15 and odds_source != "sportsbook":
        st.warning(
            f"ROI of {data['roi']:.1f}% at {threshold:.0%} threshold exceeds 15%. "
            "Backtest uses even-odds baseline. Real-world ROI will be lower."
        )
        break
    elif data["roi"] > 15 and odds_source == "sportsbook":
        st.warning(
            f"ROI of {data['roi']:.1f}% at {threshold:.0%} threshold exceeds 15% "
            "even against real sportsbook odds. Audit for data leakage."
        )
        break

st.divider()

# --- Methodology ---
st.subheader("Methodology")
if odds_source == "sportsbook":
    odds_note = f"Real sportsbook odds ({odds_coverage}/{odds_total} fights covered)"
else:
    odds_note = "Even money baseline (no sportsbook odds imported)"

st.markdown(f"""
**Simulation Parameters:**
- **Initial bankroll**: $10,000
- **Bet sizing**: Sixth-Kelly (conservative)
- **Per-bet cap**: 10% of bankroll
- **Minimum wager**: $1
- **Odds source**: {odds_note}

**Important Caveats:**
- Test data covers fights after the validation cutoff (post-2024)
- Fights without sportsbook odds are skipped when real odds are available
- No transaction costs, line movement, or liquidity constraints modeled
- Walk-forward training: models were trained only on data prior to the test period
""")
