from __future__ import annotations

import pandas as pd
import streamlit as st


def render_kpi_cards(
    ranked_df: pd.DataFrame,
    policy_df: pd.DataFrame,
    horizon_weeks: int,
    what_if_delta: dict[str, float | int] | None = None,
) -> None:
    """Render top-row executive KPI cards for shortage risk, cover, exposure, and order impact."""
    stockout_pairs = int((ranked_df["risk_status"] == "Stockout Risk").sum())
    below_ss_pairs = int((ranked_df["risk_status"] == "Below Safety Stock").sum())
    total_pairs = max(len(ranked_df), 1)
    at_risk_pct = ((stockout_pairs + below_ss_pairs) / total_pairs) * 100.0

    exposure_aed = float(ranked_df["lost_sales_exposure_aed"].sum())
    order_units = int(ranked_df["recommended_order_units"].sum())
    order_cost_aed = float(ranked_df["recommended_order_cost_aed"].sum())
    avg_dos = float(policy_df["current_dos_days"].mean()) if not policy_df.empty else 0.0

    exposure_delta_str = None
    order_delta_str = None
    if what_if_delta is not None:
        exp_diff = float(what_if_delta.get("lost_sales_delta_aed", 0.0))
        ord_diff = int(what_if_delta.get("order_units_delta", 0))
        if abs(exp_diff) > 0.01:
            exposure_delta_str = f"AED {exp_diff:+,.0f} vs base"
        if ord_diff != 0:
            order_delta_str = f"{ord_diff:+,} units vs base"

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric(
            label=f"Stockout Risk ({horizon_weeks}W)",
            value=f"{stockout_pairs:,}",
            delta=f"{below_ss_pairs:,} below SS",
            delta_color="inverse",
        )
    with c2:
        st.metric(
            label="At-Risk SKU-Markets",
            value=f"{at_risk_pct:.1f}%",
            delta=f"{stockout_pairs + below_ss_pairs:,} of {len(ranked_df):,}",
            delta_color="off",
        )
    with c3:
        st.metric(
            label=f"Lost-Sales Exposure ({horizon_weeks}W)",
            value=f"AED {exposure_aed / 1e6:,.2f}M",
            delta=exposure_delta_str,
            delta_color="inverse",
        )
    with c4:
        st.metric(
            label="Recommended Order Qty",
            value=f"{order_units:,}",
            delta=order_delta_str or f"AED {order_cost_aed / 1e6:,.2f}M COGS",
            delta_color="normal" if order_delta_str else "off",
        )
    with c5:
        st.metric(
            label="Avg Current Cover",
            value=f"{avg_dos:.1f} days",
            delta="On-Hand + GIT",
            delta_color="off",
        )
