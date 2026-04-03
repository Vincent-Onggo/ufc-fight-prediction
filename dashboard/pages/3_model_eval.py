"""Page 3 — Model Evaluation."""

import streamlit as st
import pandas as pd
from dashboard.data_layer import get_model_metrics, get_shap_values
from dashboard.components.charts import calibration_chart, shap_bar_chart, COLORS

st.header("Model Evaluation")
st.markdown(
    "<p class='muted'>Calibrated XGBoost/LightGBM classifiers evaluated on held-out test data</p>",
    unsafe_allow_html=True,
)

# Target selector
target = st.selectbox(
    "Prediction Target",
    ["over_2_5_rounds", "over_1_5_rounds", "over_3_5_rounds", "over_4_5_rounds"],
    format_func=lambda x: x.replace("_", " ").replace("over", "Over").title(),
)

with st.spinner("Loading model metrics..."):
    model_results = get_model_metrics(target=target)

if not model_results:
    st.error("No models found. Train models first with `python -m models.train_over_under`.")
    st.stop()

# --- Model Comparison Table ---
st.subheader("Model Comparison")

rows = []
for model_type, data in model_results.items():
    test_m = data["metrics"]["test"]
    val_m = data["metrics"]["val"]
    rows.append({
        "Model": model_type.upper(),
        "Test AUC": f"{test_m['roc_auc']:.3f}" if test_m['roc_auc'] else "N/A",
        "Test Brier": f"{test_m['brier_score']:.4f}",
        "Test LogLoss": f"{test_m['log_loss']:.4f}",
        "Test Accuracy": f"{test_m['accuracy']:.1%}",
        "Test F1": f"{test_m['f1']:.3f}",
        "Val AUC": f"{val_m['roc_auc']:.3f}" if val_m['roc_auc'] else "N/A",
        "Val Brier": f"{val_m['brier_score']:.4f}",
        "N (test)": test_m["n_samples"],
        "Base Rate": f"{test_m['positive_rate']:.1%}",
    })

comparison_df = pd.DataFrame(rows)
st.dataframe(comparison_df, use_container_width=True, hide_index=True)

st.divider()

# --- Detailed metrics per model ---
st.subheader("Detailed Analysis")

model_tabs = st.tabs([mt.upper() for mt in model_results.keys()])

for tab, (model_type, data) in zip(model_tabs, model_results.items()):
    with tab:
        # Split metrics
        st.markdown("**Metrics by Split**")
        split_rows = []
        for split_name, m in data["metrics"].items():
            split_rows.append({
                "Split": split_name.capitalize(),
                "N": m["n_samples"],
                "AUC": f"{m['roc_auc']:.3f}" if m['roc_auc'] else "N/A",
                "Brier": f"{m['brier_score']:.4f}",
                "LogLoss": f"{m['log_loss']:.4f}",
                "Accuracy": f"{m['accuracy']:.1%}",
                "F1": f"{m['f1']:.3f}",
                "Base Rate": f"{m['positive_rate']:.1%}",
            })
        st.dataframe(pd.DataFrame(split_rows), use_container_width=True, hide_index=True)

        # Calibration plot
        st.markdown("**Calibration — Test Set**")
        preds = data["predictions"]["test"]
        fig = calibration_chart(
            preds["y_true"], preds["y_proba"],
            title=f"{model_type.upper()} — {target.replace('_', ' ').title()}",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Calibration on val set
        with st.expander("Calibration — Validation Set"):
            val_preds = data["predictions"]["val"]
            fig_val = calibration_chart(
                val_preds["y_true"], val_preds["y_proba"],
                title=f"{model_type.upper()} — Validation",
            )
            st.plotly_chart(fig_val, use_container_width=True)

st.divider()

# --- SHAP Analysis ---
st.subheader("SHAP Feature Importance")

shap_model = st.selectbox(
    "Model for SHAP",
    [mt for mt in model_results.keys() if mt in ("xgboost", "lightgbm")],
    format_func=str.upper,
)

if shap_model:
    with st.spinner("Computing SHAP values (this may take a moment)..."):
        try:
            shap_data = get_shap_values(target=target, model_type=shap_model)
            st.plotly_chart(
                shap_bar_chart(shap_data["importance"], top_n=20),
                use_container_width=True,
            )

            with st.expander("Full SHAP Importance Table"):
                st.dataframe(
                    shap_data["importance"].reset_index(drop=True),
                    use_container_width=True, hide_index=True,
                )
        except Exception as e:
            st.error(f"SHAP computation failed: {e}")

st.divider()

# --- Hyperparameters ---
st.subheader("Hyperparameters (Optuna-tuned)")
st.markdown("150 trials with walk-forward CV objective (mean validation AUC)")

col1, col2 = st.columns(2)
with col1:
    st.markdown("**XGBoost**")
    st.code("""
n_estimators: 282
max_depth: 2
learning_rate: 0.049
min_child_weight: 9
subsample: 0.657
colsample_bytree: 0.582
reg_alpha: 0.256
reg_lambda: 3.594
gamma: 8.372
""")

with col2:
    st.markdown("**LightGBM**")
    st.code("""
n_estimators: 695
max_depth: 2
learning_rate: 0.011
min_child_samples: 86
subsample: 0.838
colsample_bytree: 0.374
reg_alpha: 0.097
reg_lambda: 8.357
num_leaves: 17
""")

st.markdown(
    "<p class='muted'>Both models converged to shallow trees (depth 2) with strong regularization — "
    "suggesting the signal is subtle and overfitting is the main risk.</p>",
    unsafe_allow_html=True,
)
