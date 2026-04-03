"""Plotly chart builders for the UFC dashboard."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.calibration import calibration_curve


# Color palette
COLORS = {
    "red": "#e63946",
    "gold": "#f5a623",
    "green": "#2ea043",
    "blue": "#58a6ff",
    "purple": "#bc8cff",
    "cyan": "#39d2c0",
    "muted": "#8b949e",
    "bg": "#0e1117",
    "card": "#1a1d23",
    "border": "#2d333b",
    "text": "#f0f6fc",
}

THRESHOLD_COLORS = {
    0.02: "#8b949e",
    0.05: "#58a6ff",
    0.08: "#f5a623",
    0.10: "#e63946",
    0.15: "#bc8cff",
}

LAYOUT_DEFAULTS = dict(
    plot_bgcolor="#0e1117",
    paper_bgcolor="#0e1117",
    font=dict(color="#f0f6fc", family="Inter, sans-serif"),
    margin=dict(l=40, r=20, t=50, b=40),
)


def calibration_chart(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10, title: str = "") -> go.Figure:
    """Create a calibration reliability diagram with prediction distribution."""
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=n_bins, strategy="uniform")

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Reliability Diagram", "Prediction Distribution"],
        horizontal_spacing=0.12,
    )

    # Perfect calibration line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines", line=dict(color=COLORS["muted"], dash="dash", width=1),
        name="Perfect", showlegend=False,
    ), row=1, col=1)

    # Model calibration curve
    fig.add_trace(go.Scatter(
        x=prob_pred, y=prob_true,
        mode="lines+markers",
        line=dict(color=COLORS["red"], width=2),
        marker=dict(size=8, color=COLORS["red"]),
        name="Model",
    ), row=1, col=1)

    # Prediction distribution
    fig.add_trace(go.Histogram(
        x=y_proba[y_true == 0], nbinsx=30, opacity=0.6,
        marker_color=COLORS["blue"], name="Actual Under", histnorm="probability density",
    ), row=1, col=2)
    fig.add_trace(go.Histogram(
        x=y_proba[y_true == 1], nbinsx=30, opacity=0.6,
        marker_color=COLORS["red"], name="Actual Over", histnorm="probability density",
    ), row=1, col=2)

    fig.update_xaxes(title_text="Predicted Probability", row=1, col=1,
                     gridcolor=COLORS["border"], range=[0, 1])
    fig.update_yaxes(title_text="Actual Frequency", row=1, col=1,
                     gridcolor=COLORS["border"], range=[0, 1])
    fig.update_xaxes(title_text="Predicted Probability", row=1, col=2,
                     gridcolor=COLORS["border"])
    fig.update_yaxes(title_text="Density", row=1, col=2,
                     gridcolor=COLORS["border"])

    fig.update_layout(
        title=title, height=400, barmode="overlay",
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        **LAYOUT_DEFAULTS,
    )
    return fig


def shap_bar_chart(importance_df: pd.DataFrame, top_n: int = 20) -> go.Figure:
    """Create a horizontal bar chart of SHAP feature importance."""
    df = importance_df.head(top_n).sort_values("mean_abs_shap", ascending=True)

    # Clean feature names for display
    display_names = df["feature"].str.replace("f1_", "F1 ", regex=False) \
        .str.replace("f2_", "F2 ", regex=False) \
        .str.replace("diff_", "\u0394 ", regex=False) \
        .str.replace("_", " ", regex=False).str.title()

    fig = go.Figure(go.Bar(
        x=df["mean_abs_shap"],
        y=display_names,
        orientation="h",
        marker=dict(
            color=df["mean_abs_shap"],
            colorscale=[[0, COLORS["blue"]], [1, COLORS["red"]]],
        ),
        text=[f"{v:.4f}" for v in df["mean_abs_shap"]],
        textposition="outside",
        textfont=dict(size=10),
    ))

    fig.update_layout(
        title="Top SHAP Feature Importance (Mean |SHAP|)",
        xaxis_title="Mean |SHAP Value|",
        height=max(400, top_n * 25),
        yaxis=dict(tickfont=dict(size=11)),
        xaxis=dict(gridcolor=COLORS["border"]),
        **LAYOUT_DEFAULTS,
    )
    return fig


def equity_curve(backtest_results: dict, initial_bankroll: float = 10000.0) -> go.Figure:
    """Create equity curve chart with multiple edge thresholds."""
    fig = go.Figure()

    # Initial bankroll reference line
    fig.add_hline(
        y=initial_bankroll, line_dash="dash",
        line_color=COLORS["muted"], line_width=1,
        annotation_text=f"Initial: ${initial_bankroll:,.0f}",
        annotation_position="bottom right",
        annotation_font_color=COLORS["muted"],
    )

    for threshold, data in sorted(backtest_results.items()):
        color = THRESHOLD_COLORS.get(threshold, COLORS["muted"])
        equity = data["equity"]
        roi = data["roi"]

        fig.add_trace(go.Scatter(
            x=list(range(len(equity))),
            y=equity,
            mode="lines",
            name=f"Edge > {threshold:.0%} (ROI: {roi:.1f}%)",
            line=dict(color=color, width=2),
            hovertemplate="Bet #%{x}<br>Bankroll: $%{y:,.0f}<extra></extra>",
        ))

    fig.update_layout(
        title="Equity Curve — Simulated Bankroll Over Time",
        xaxis_title="Bet Number",
        yaxis_title="Bankroll ($)",
        height=450,
        xaxis=dict(gridcolor=COLORS["border"]),
        yaxis=dict(gridcolor=COLORS["border"], tickformat="$,.0f"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        **LAYOUT_DEFAULTS,
    )
    return fig


def radar_chart(
    style1: dict, style2: dict,
    name1: str = "Fighter 1", name2: str = "Fighter 2",
    labels: list[str] | None = None,
) -> go.Figure:
    """Create a radar chart comparing two fighter style vectors."""
    if labels is None:
        labels = [
            "Striking Rate", "Striking Acc", "Head %", "Body %",
            "Leg %", "Distance %", "Clinch %", "Ground %",
            "TD Rate", "TD Acc", "Sub Rate", "Ctrl/Fight", "KD Rate",
        ]
    keys = [
        "striking_rate", "striking_accuracy", "head_pct", "body_pct",
        "leg_pct", "distance_pct", "clinch_pct", "ground_pct",
        "td_rate", "td_accuracy", "sub_rate", "ctrl_per_fight", "kd_rate",
    ]

    vals1 = [style1.get(k, 0) or 0 for k in keys]
    vals2 = [style2.get(k, 0) or 0 for k in keys]

    # Normalize to 0-1 range
    max_vals = [max(v1, v2, 0.001) for v1, v2 in zip(vals1, vals2)]
    vals1_norm = [v / m for v, m in zip(vals1, max_vals)]
    vals2_norm = [v / m for v, m in zip(vals2, max_vals)]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals1_norm + [vals1_norm[0]],
        theta=labels + [labels[0]],
        fill="toself", fillcolor=f"rgba(230, 57, 70, 0.15)",
        line=dict(color=COLORS["red"], width=2),
        name=name1,
    ))
    fig.add_trace(go.Scatterpolar(
        r=vals2_norm + [vals2_norm[0]],
        theta=labels + [labels[0]],
        fill="toself", fillcolor=f"rgba(88, 166, 255, 0.15)",
        line=dict(color=COLORS["blue"], width=2),
        name=name2,
    ))

    fig.update_layout(
        polar=dict(
            bgcolor=COLORS["card"],
            radialaxis=dict(visible=True, range=[0, 1], gridcolor=COLORS["border"],
                          tickfont=dict(size=8, color=COLORS["muted"])),
            angularaxis=dict(gridcolor=COLORS["border"],
                           tickfont=dict(size=10, color=COLORS["text"])),
        ),
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        **LAYOUT_DEFAULTS,
    )
    return fig


def matchup_heatmap(matrix_df: pd.DataFrame) -> go.Figure:
    """Create an archetype matchup heatmap."""
    if matrix_df is None or matrix_df.empty:
        return go.Figure()

    # Pivot for heatmap
    pivot = matrix_df.pivot_table(
        index="archetype_1", columns="archetype_2",
        values="avg_duration", aggfunc="mean",
    )

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns,
        y=pivot.index,
        colorscale=[[0, COLORS["red"]], [0.5, COLORS["gold"]], [1, COLORS["blue"]]],
        colorbar=dict(title="Avg Duration (s)", tickfont=dict(color=COLORS["text"])),
        hovertemplate="<b>%{y}</b> vs <b>%{x}</b><br>Avg Duration: %{z:.0f}s<extra></extra>",
    ))

    fig.update_layout(
        title="Archetype Matchup Matrix — Average Fight Duration",
        xaxis=dict(tickangle=-45, tickfont=dict(size=10)),
        yaxis=dict(tickfont=dict(size=10)),
        height=500,
        **LAYOUT_DEFAULTS,
    )
    return fig


def fights_over_time(df: pd.DataFrame) -> go.Figure:
    """Create a line chart of fights per year."""
    fig = go.Figure(go.Bar(
        x=df["year"], y=df["count"],
        marker=dict(color=COLORS["red"], opacity=0.8),
        text=df["count"], textposition="outside",
        textfont=dict(size=10),
    ))

    fig.update_layout(
        title="UFC Fights Per Year",
        xaxis_title="Year",
        yaxis_title="Number of Fights",
        height=350,
        xaxis=dict(gridcolor=COLORS["border"], dtick=2),
        yaxis=dict(gridcolor=COLORS["border"]),
        **LAYOUT_DEFAULTS,
    )
    return fig


def weight_class_chart(df: pd.DataFrame) -> go.Figure:
    """Create a horizontal bar chart of weight class distribution."""
    df = df.sort_values("count", ascending=True)

    colors = [COLORS["gold"] if "Women" in wc else COLORS["red"] for wc in df["weight_class"]]

    fig = go.Figure(go.Bar(
        x=df["count"], y=df["weight_class"],
        orientation="h",
        marker=dict(color=colors, opacity=0.85),
        text=df["count"], textposition="outside",
        textfont=dict(size=10),
    ))

    fig.update_layout(
        title="Fights by Weight Class",
        xaxis_title="Number of Fights",
        height=max(350, len(df) * 30),
        xaxis=dict(gridcolor=COLORS["border"]),
        yaxis=dict(tickfont=dict(size=11)),
        **LAYOUT_DEFAULTS,
    )
    return fig


def finish_method_chart(df: pd.DataFrame) -> go.Figure:
    """Create a donut chart of finish methods."""
    colors = [COLORS["red"], COLORS["blue"], COLORS["gold"], COLORS["muted"]]

    fig = go.Figure(go.Pie(
        labels=df["method_group"], values=df["count"],
        hole=0.5,
        marker=dict(colors=colors[:len(df)]),
        textinfo="label+percent",
        textfont=dict(size=12),
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
    ))

    fig.update_layout(
        title="Fight Outcomes",
        height=350,
        showlegend=False,
        **LAYOUT_DEFAULTS,
    )
    return fig
