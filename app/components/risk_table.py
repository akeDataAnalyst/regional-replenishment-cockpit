from __future__ import annotations

import pandas as pd
import streamlit as st

from src.brief_generator import recommend_planner_action


def render_shortage_risk_table(ranked_df: pd.DataFrame, max_rows: int = 200) -> pd.DataFrame:
    """Display the prioritized shortage-risk table with planner actions and return the formatted view."""
    if ranked_df.empty:
        st.info("No SKU-market rows match the current filter selection.")
        return ranked_df

    work = ranked_df.copy()
    work["planner_action"] = [recommend_planner_action(r) for r in work.itertuples(index=False)]
    work["stockout_week_label"] = work["first_stockout_week"].apply(
        lambda w: f"W{int(w)}" if pd.notna(w) else "—"
    )

    display_cols = [
        "risk_rank",
        "risk_status",
        "sku_id",
        "category",
        "product_line",
        "shade_code",
        "market_name",
        "abc_class",
        "on_hand_units",
        "in_transit_units",
        "effective_ss_units",
        "stockout_week_label",
        "at_risk_units",
        "lost_sales_exposure_aed",
        "recommended_order_units",
        "recommended_order_cost_aed",
        "planner_action",
    ]

    view_df = work[display_cols].head(max_rows).rename(
        columns={
            "risk_rank": "Rank",
            "risk_status": "Status",
            "sku_id": "SKU",
            "category": "Category",
            "product_line": "Product Line",
            "shade_code": "Shade",
            "market_name": "Market",
            "abc_class": "ABC",
            "on_hand_units": "On-Hand",
            "in_transit_units": "In-Transit",
            "effective_ss_units": "Safety Stock",
            "stockout_week_label": "1st Stockout",
            "at_risk_units": "At-Risk Units",
            "lost_sales_exposure_aed": "Exposure (AED)",
            "recommended_order_units": "Order Qty",
            "recommended_order_cost_aed": "Order Cost (AED)",
            "planner_action": "Recommended Action",
        }
    )

    st.dataframe(
        view_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Rank": st.column_config.NumberColumn(format="%d", width="small"),
            "On-Hand": st.column_config.NumberColumn(format="%,.0f"),
            "In-Transit": st.column_config.NumberColumn(format="%,.0f"),
            "Safety Stock": st.column_config.NumberColumn(format="%,.0f"),
            "At-Risk Units": st.column_config.NumberColumn(format="%,.0f"),
            "Exposure (AED)": st.column_config.NumberColumn(format="AED %,.2f"),
            "Order Qty": st.column_config.NumberColumn(format="%,d"),
            "Order Cost (AED)": st.column_config.NumberColumn(format="AED %,.2f"),
        },
    )
    return work
