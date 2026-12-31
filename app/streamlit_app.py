from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.kpi_cards import render_kpi_cards
from app.components.risk_table import render_shortage_risk_table
from app.components.what_if_panel import render_what_if_sidebar
from src.brief_generator import build_weekly_planner_brief, save_weekly_planner_brief
from src.inventory_policy import compare_naive_vs_segmented_policy
from src.projection_engine import (
    compute_what_if_order_delta,
    project_weekly_stock,
    rank_shortage_risks,
)

st.set_page_config(
    page_title="Regional Replenishment & Shortage-Risk Cockpit",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_cockpit_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed policy, forecast, and error tables alongside raw open POs."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    proc_dir = PROJECT_ROOT / "data" / "processed"

    policy_df = pd.read_parquet(proc_dir / "inventory_policy_table.parquet")
    forecasts_df = pd.read_parquet(proc_dir / "forward_forecasts_8w.parquet")
    errors_df = pd.read_parquet(proc_dir / "sku_market_forecast_errors.parquet")
    open_pos_df = pd.read_parquet(raw_dir / "open_pos.parquet")
    return policy_df, forecasts_df, errors_df, open_pos_df


@st.cache_data(show_spinner=False)
def run_cached_simulation(
    policy_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    open_pos_df: pd.DataFrame,
    horizon_weeks: int,
    forecast_col: str,
    promo_lift_pct: float,
    lead_time_delta_weeks: float,
    service_level_override: float | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int]]:
    """Run forward stock projection, shortage-risk ranking, and baseline vs. scenario delta."""
    projected_df = project_weekly_stock(
        policy_df=policy_df,
        forecasts_df=forecasts_df,
        open_pos_df=open_pos_df,
        horizon_weeks=horizon_weeks,
        forecast_col=forecast_col,
        promo_lift_pct=promo_lift_pct,
        lead_time_delta_weeks=lead_time_delta_weeks,
        service_level_override=service_level_override,
    )
    ranked_df = rank_shortage_risks(projected_df, horizon_weeks=horizon_weeks)

    has_override = (
        abs(promo_lift_pct) > 1e-6
        or abs(lead_time_delta_weeks) > 1e-6
        or service_level_override is not None
    )
    if has_override:
        delta_dict = compute_what_if_order_delta(
            policy_df=policy_df,
            forecasts_df=forecasts_df,
            open_pos_df=open_pos_df,
            horizon_weeks=horizon_weeks,
            forecast_col=forecast_col,
            promo_lift_pct=promo_lift_pct,
            lead_time_delta_weeks=lead_time_delta_weeks,
            service_level_override=service_level_override,
        )
    else:
        delta_dict = {
            "order_units_delta": 0,
            "lost_sales_delta_aed": 0.0,
            "order_cost_delta_aed": 0.0,
        }

    return projected_df, ranked_df, delta_dict

def build_forecast_error_summary(errors_df: pd.DataFrame) -> pd.DataFrame | None:
    """Build a model-level WMAPE and bias summary supporting both long and wide schemas."""
    if errors_df.empty:
        return None

    if {"model", "wmape"}.issubset(errors_df.columns):
        agg_map: dict[str, tuple[str, str]] = {"Median Pair WMAPE (%)": ("wmape", "median")}
        if "bias" in errors_df.columns:
            agg_map["Mean Pair Bias (%)"] = ("bias", "mean")

        grouped = errors_df.groupby("model", as_index=False).agg(**agg_map)
        grouped["Median Pair WMAPE (%)"] = (grouped["Median Pair WMAPE (%)"] * 100.0).round(2)
        if "Mean Pair Bias (%)" in grouped.columns:
            grouped["Mean Pair Bias (%)"] = (grouped["Mean Pair Bias (%)"] * 100.0).round(2)
        return grouped

    model_specs = [
        (
            "Moving Average (4W)",
            ["wmape_ma", "wmape_moving_avg", "ma_wmape"],
            ["bias_ma", "bias_moving_avg", "ma_bias"],
        ),
        (
            "Exp. Smoothing (alpha=0.3)",
            ["wmape_ses", "wmape_exp_smoothing", "ses_wmape"],
            ["bias_ses", "bias_exp_smoothing", "ses_bias"],
        ),
        (
            "Seasonal Naive (52W)",
            ["wmape_snaive", "wmape_seasonal_naive", "snaive_wmape"],
            ["bias_snaive", "bias_seasonal_naive", "snaive_bias"],
        ),
    ]

    rows: list[dict[str, str | float]] = []
    for label, wmape_cols, bias_cols in model_specs:
        w_col = next((c for c in wmape_cols if c in errors_df.columns), None)
        if w_col is None:
            continue
        entry: dict[str, str | float] = {
            "Model": label,
            "Median Pair WMAPE (%)": round(float(errors_df[w_col].median() * 100.0), 2),
        }
        b_col = next((c for c in bias_cols if c in errors_df.columns), None)
        if b_col is not None:
            entry["Mean Pair Bias (%)"] = round(float(errors_df[b_col].mean() * 100.0), 2)
        rows.append(entry)

    return pd.DataFrame(rows) if rows else None


def build_sku_trajectory_chart(sku_proj: pd.DataFrame, title: str) -> go.Figure:
    """Plot weekly projected ending stock, safety stock threshold, demand, and PO receipts."""
    weeks = [f"W{int(w)}" for w in sku_proj["forecast_week"]]
    ss_line = float(sku_proj["effective_ss_units"].iloc[0])

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=weeks,
            y=sku_proj["adjusted_demand_units"],
            name="Forecast Demand",
            marker_color="#94A3B8",
            opacity=0.55,
        )
    )
    fig.add_trace(
        go.Bar(
            x=weeks,
            y=sku_proj["scheduled_receipts_units"],
            name="Scheduled PO Receipts",
            marker_color="#10B981",
            opacity=0.75,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=weeks,
            y=sku_proj["projected_ending_stock"],
            name="Projected Ending Stock",
            mode="lines+markers",
            line=dict(color="#EC4899", width=3),
            marker=dict(size=8),
        )
    )
    fig.add_hline(
        y=ss_line,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"Safety Stock ({ss_line:,.0f} u)",
        annotation_position="top right",
    )
    fig.update_layout(
        title=title,
        barmode="group",
        height=390,
        margin=dict(l=20, r=20, t=50, b=20),
        yaxis_title="Units",
        xaxis_title="Planning Week",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        template="plotly_white",
    )
    return fig


def main() -> None:
    st.title("Regional Replenishment & Shortage-Risk Cockpit")
    st.caption(
        "Gulf & Levant S&OE Control Tower | 800 SKUs × 6 Markets [`DXB_UAE`, `RUH_KSA`, `KWI_KWT`, `DOH_QAT`, `BEY_LBN`, `AMM_JOR`] | Currency: AED"
    )

    try:
        policy_df, forecasts_df, errors_df, open_pos_df = load_cockpit_datasets()
    except FileNotFoundError as exc:
        st.error(
            f"Missing required Parquet dataset: `{exc}`. Run `python -m src.data_generator` and Notebooks 02–04 first."
        )
        st.stop()

    all_markets = sorted(policy_df["market_name"].unique().tolist())
    all_categories = sorted(policy_df["category"].unique().tolist())

    controls = render_what_if_sidebar(markets=all_markets, categories=all_categories)

    scope_mask = (
        policy_df["market_name"].isin(controls["selected_markets"])
        & policy_df["category"].isin(controls["selected_categories"])
        & policy_df["abc_class"].isin(controls["selected_abc"])
    )
    scoped_policy = policy_df[scope_mask].copy()
    if scoped_policy.empty:
        st.warning("No SKU-market pairs match the selected sidebar filters.")
        st.stop()

    valid_pairs = scoped_policy[["sku_id", "market_id"]].drop_duplicates()
    scoped_forecasts = forecasts_df.merge(valid_pairs, on=["sku_id", "market_id"], how="inner")
    scoped_pos = open_pos_df.merge(valid_pairs, on=["sku_id", "market_id"], how="inner")

    projected_df, ranked_df, what_if_delta = run_cached_simulation(
        policy_df=scoped_policy,
        forecasts_df=scoped_forecasts,
        open_pos_df=scoped_pos,
        horizon_weeks=controls["horizon_weeks"],
        forecast_col=controls["forecast_col"],
        promo_lift_pct=controls["promo_lift_pct"],
        lead_time_delta_weeks=controls["lead_time_delta_weeks"],
        service_level_override=controls["service_level_override"],
    )

    display_ranked = (
        ranked_df[ranked_df["risk_status"] != "Healthy"].reset_index(drop=True)
        if controls["risk_only"]
        else ranked_df
    )

    render_kpi_cards(
        ranked_df=ranked_df,
        policy_df=scoped_policy,
        horizon_weeks=controls["horizon_weeks"],
        what_if_delta=what_if_delta,
    )

    st.divider()

    tab_risk, tab_traj, tab_policy, tab_brief = st.tabs(
        [
            "1. Shortage-Risk Triage & Order Export",
            "2. SKU-Market Stock Trajectory",
            "3. Safety Stock & Forecast Benchmark",
            "4. Weekly Planner Brief",
        ]
    )

    with tab_risk:
        col_hdr, col_dl = st.columns([3, 1])
        with col_hdr:
            st.subheader(f"Prioritized Shortage Risks ({controls['horizon_weeks']}-Week Horizon)")
            st.caption(
                f"Showing top `{min(250, len(display_ranked)):,}` of `{len(display_ranked):,}` filtered SKU-market pairs ranked by lost-sales exposure (AED)."
            )
        with col_dl:
            order_export = display_ranked[display_ranked["recommended_order_units"] > 0].copy()
            csv_bytes = order_export.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"Download Order Proposal CSV ({len(order_export):,} lines)",
                data=csv_bytes,
                file_name=f"nyx_replenishment_orders_{controls['horizon_weeks']}w.csv",
                mime="text/csv",
                use_container_width=True,
            )

        render_shortage_risk_table(display_ranked, max_rows=250)

        st.markdown("#### Regional Risk Aggregation")
        mkt_agg = (
            ranked_df.groupby(["market_id", "market_name", "region"], as_index=False)
            .agg(
                pairs=("sku_id", "count"),
                stockout_pairs=("risk_status", lambda s: int((s == "Stockout Risk").sum())),
                below_ss_pairs=("risk_status", lambda s: int((s == "Below Safety Stock").sum())),
                lost_sales_exposure_aed=("lost_sales_exposure_aed", "sum"),
                recommended_order_units=("recommended_order_units", "sum"),
                recommended_order_cost_aed=("recommended_order_cost_aed", "sum"),
            )
            .sort_values("lost_sales_exposure_aed", ascending=False)
        )
        st.dataframe(
            mkt_agg,
            use_container_width=True,
            hide_index=True,
            column_config={
                "lost_sales_exposure_aed": st.column_config.NumberColumn("Exposure (AED)", format="AED %,.2f"),
                "recommended_order_units": st.column_config.NumberColumn("Order Qty", format="%,d"),
                "recommended_order_cost_aed": st.column_config.NumberColumn("Order Cost (AED)", format="AED %,.2f"),
            },
        )

    with tab_traj:
        st.subheader("Weekly Inventory Trajectory & Safety Stock Guardrail")
        top_candidates = display_ranked.head(100) if not display_ranked.empty else ranked_df.head(100)
        pair_labels = [
            f"#{int(r.risk_rank)} | {r.sku_id} ({r.product_line} - {r.shade_code}) | {r.market_name} [{r.risk_status}]"
            for r in top_candidates.itertuples(index=False)
        ]
        selected_idx = st.selectbox(
            "Select SKU-Market Pair to Inspect Weekly Run-Out Curve",
            options=range(len(pair_labels)),
            format_func=lambda i: pair_labels[i],
        )
        chosen_row = top_candidates.iloc[selected_idx]
        sku_traj = projected_df[
            (projected_df["sku_id"] == chosen_row["sku_id"])
            & (projected_df["market_id"] == chosen_row["market_id"])
        ].sort_values("horizon_step")

        chart_title = (
            f"{chosen_row['sku_id']} ({chosen_row['product_line']} — {chosen_row['shade_code']}) | "
            f"{chosen_row['market_name']} (ABC Class {chosen_row['abc_class']})"
        )
        st.plotly_chart(build_sku_trajectory_chart(sku_traj, chart_title), use_container_width=True)

        st.dataframe(
            sku_traj[
                [
                    "forecast_week",
                    "baseline_forecast_units",
                    "adjusted_demand_units",
                    "scheduled_receipts_units",
                    "projected_ending_stock",
                    "effective_ss_units",
                    "unmet_demand_units",
                    "below_ss_flag",
                    "stockout_flag",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    with tab_policy:
        st.subheader("Naive Flat Buffer vs. Segmented Safety Stock Policy")
        st.caption(
            "Compares a uniform 2-week naive buffer against ABC-segmented safety stock incorporating both demand and lead-time variance."
        )
        bench_df = compare_naive_vs_segmented_policy(scoped_policy)
        st.dataframe(
            bench_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "avg_naive_sl_pct": st.column_config.NumberColumn("Naive SL (%)", format="%.2f%%"),
                "avg_segmented_sl_pct": st.column_config.NumberColumn("Segmented Target SL (%)", format="%.2f%%"),
                "naive_ss_cost_aed": st.column_config.NumberColumn("Naive SS Cost (AED)", format="AED %,.2f"),
                "segmented_ss_cost_aed": st.column_config.NumberColumn("Segmented SS Cost (AED)", format="AED %,.2f"),
                "ss_cost_delta_aed": st.column_config.NumberColumn("Buffer Cost Delta (AED)", format="AED %+,.2f"),
            },
        )

        st.markdown("#### Holdout Forecast Accuracy Summary (Scoped Pairs)")
        scoped_err = errors_df.merge(valid_pairs, on=["sku_id", "market_id"], how="inner")
        err_summary = build_forecast_error_summary(scoped_err)
        if err_summary is not None and not err_summary.empty:
            st.dataframe(err_summary, use_container_width=True, hide_index=True)
        else:
            st.info(f"No matching forecast error metrics found. Columns: {list(scoped_err.columns)}")

    with tab_brief:
        st.subheader("Plain-Language Weekly Planner Brief")
        brief_md = build_weekly_planner_brief(
            ranked_df=ranked_df,
            horizon_weeks=controls["horizon_weeks"],
            promo_lift_pct=controls["promo_lift_pct"],
            lead_time_delta_weeks=controls["lead_time_delta_weeks"],
            service_level_override=controls["service_level_override"],
            top_n=10,
        )

        b_col1, b_col2 = st.columns([1, 1])
        with b_col1:
            st.download_button(
                label="Download Weekly Planner Brief (.md)",
                data=brief_md.encode("utf-8"),
                file_name=f"weekly_planner_brief_{controls['horizon_weeks']}w.md",
                mime="text/markdown",
            )
        with b_col2:
            if st.button("Overwrite docs/weekly_planner_brief.md"):
                saved = save_weekly_planner_brief(brief_md, PROJECT_ROOT / "docs" / "weekly_planner_brief.md")
                st.success(f"Updated `{saved}`")

        st.markdown(brief_md)


if __name__ == "__main__":
    main()
