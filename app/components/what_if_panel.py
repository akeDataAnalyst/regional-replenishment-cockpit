from __future__ import annotations

from typing import Any
import streamlit as st


def render_what_if_sidebar(markets: list[str], categories: list[str]) -> dict[str, Any]:
    """Render sidebar filters and interactive replenishment what-if simulation controls."""
    st.sidebar.header("Scope Filters")
    selected_markets = st.sidebar.multiselect(
        "Markets (Gulf & Levant)",
        options=markets,
        default=markets,
    )
    selected_categories = st.sidebar.multiselect(
        "Categories",
        options=categories,
        default=categories,
    )
    selected_abc = st.sidebar.multiselect(
        "ABC Priority Tiers",
        options=["A", "B", "C"],
        default=["A", "B", "C"],
    )
    risk_only = st.sidebar.checkbox("Show At-Risk Rows Only (Exclude Healthy)", value=False)

    st.sidebar.divider()
    st.sidebar.header("What-If Scenario Levers")

    horizon_weeks = st.sidebar.slider(
        "Projection Horizon (Weeks)",
        min_value=4,
        max_value=8,
        value=4,
        step=1,
        help="4 weeks = frozen replenishment window; 8 weeks = full ordering horizon.",
    )

    promo_lift_pct = st.sidebar.slider(
        "Promotional / Social Uplift (%)",
        min_value=-20,
        max_value=80,
        value=0,
        step=5,
        help="Simulate viral TikTok/Instagram demand surges or regional promo campaigns.",
    )

    lead_time_delta_weeks = st.sidebar.slider(
        "Supplier Lead-Time Shift (Weeks)",
        min_value=-1.0,
        max_value=3.0,
        value=0.0,
        step=0.5,
        help="Positive values simulate port/customs congestion; negative values simulate air-freight expediting.",
    )

    use_sl_override = st.sidebar.checkbox("Override ABC Service-Level Target", value=False)
    service_level_override: float | None = None
    if use_sl_override:
        sl_pct = st.sidebar.slider(
            "Uniform Target Cycle Service Level (%)",
            min_value=90.0,
            max_value=99.5,
            value=98.5,
            step=0.5,
        )
        service_level_override = round(sl_pct / 100.0, 4)

    forecast_choice = st.sidebar.selectbox(
        "Baseline Forecast Model",
        options=[
            ("Exp. Smoothing (alpha=0.3) [Best]", "fcst_exp_smoothing"),
            ("Moving Average (4W)", "fcst_moving_avg"),
            ("Seasonal Naive (52W)", "fcst_seasonal_naive"),
        ],
        format_func=lambda item: item[0],
    )

    return {
        "selected_markets": selected_markets or markets,
        "selected_categories": selected_categories or categories,
        "selected_abc": selected_abc or ["A", "B", "C"],
        "risk_only": risk_only,
        "horizon_weeks": int(horizon_weeks),
        "promo_lift_pct": float(promo_lift_pct),
        "lead_time_delta_weeks": float(lead_time_delta_weeks),
        "service_level_override": service_level_override,
        "forecast_col": forecast_choice[1],
    }
