from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.inventory_policy import compute_full_safety_stock, service_level_to_z


def project_weekly_stock(
    policy_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    open_pos_df: pd.DataFrame,
    horizon_weeks: int = 8,
    forecast_col: str = "fcst_exp_smoothing",
    promo_lift_pct: float = 0.0,
    lead_time_delta_weeks: float = 0.0,
    service_level_override: float | None = None,
) -> pd.DataFrame:
    """Project weekly stock over `horizon_weeks` (typically 4 to 8 weeks) for each
    `(sku_id, market_id)` pair, incorporating scheduled PO arrivals, promotional uplift,
    and optional lead-time / service-level what-if overrides.
    """
    if not (1 <= horizon_weeks <= 16):
        raise ValueError(f"horizon_weeks must be between 1 and 16, got {horizon_weeks}")
    if promo_lift_pct < -0.90:
        raise ValueError(f"promo_lift_pct cannot reduce demand by more than 90%, got {promo_lift_pct}")
    if forecast_col not in forecasts_df.columns:
        raise ValueError(f"forecast_col '{forecast_col}' not found in forecasts_df")

    base_cols = [
        "sku_id",
        "market_id",
        "category",
        "product_line",
        "shade_code",
        "market_name",
        "region",
        "abc_class",
        "on_hand_units",
        "in_transit_units",
        "demand_mean_12w",
        "demand_std_12w",
        "base_lead_time_weeks",
        "lead_time_std_weeks",
        "full_ss_units",
        "unit_price_aed",
        "unit_cogs_aed",
    ]
    missing_base = set(base_cols) - set(policy_df.columns)
    if missing_base:
        raise ValueError(f"Missing required columns in policy_df: {sorted(missing_base)}")

    work_policy = policy_df[base_cols].copy()

    # Apply what-if adjustments to lead time and target safety stock
    adj_lt = np.maximum(0.5, work_policy["base_lead_time_weeks"].to_numpy(dtype=float) + float(lead_time_delta_weeks))
    work_policy["effective_lead_time_weeks"] = np.round(adj_lt, 2)

    if service_level_override is not None:
        z_val = service_level_to_z(float(service_level_override))
        work_policy["effective_ss_units"] = np.round(
            compute_full_safety_stock(
                avg_demand=work_policy["demand_mean_12w"].to_numpy(dtype=float),
                demand_std=work_policy["demand_std_12w"].to_numpy(dtype=float),
                avg_lead_time_weeks=work_policy["effective_lead_time_weeks"].to_numpy(dtype=float),
                lead_time_std_weeks=work_policy["lead_time_std_weeks"].to_numpy(dtype=float),
                z_score=z_val,
            ),
            2,
        )
    else:
        work_policy["effective_ss_units"] = work_policy["full_ss_units"].astype(float)

    # Filter forecast rows to selected horizon and apply promotional uplift
    fcst_sub = forecasts_df[forecasts_df["horizon_step"] <= horizon_weeks][
        ["sku_id", "market_id", "forecast_week", "horizon_step", forecast_col]
    ].copy()
    promo_multiplier = 1.0 + (float(promo_lift_pct) / 100.0)
    fcst_sub["adjusted_demand_units"] = np.maximum(0.0, fcst_sub[forecast_col].to_numpy(dtype=float) * promo_multiplier)

    # Aggregate open PO arrivals per (sku_id, market_id, arrival_week)
    if open_pos_df is not None and not open_pos_df.empty:
        po_work = open_pos_df.copy()
        delay_shift = int(np.rint(float(lead_time_delta_weeks)))
        po_work["adjusted_arrival_week"] = po_work["expected_arrival_week"].astype(int) + delay_shift
        origin_wk = int(fcst_sub["forecast_week"].min()) - 1
        po_work["arrival_step"] = po_work["adjusted_arrival_week"] - origin_wk

        po_agg = (
            po_work[(po_work["arrival_step"] >= 1) & (po_work["arrival_step"] <= horizon_weeks)]
            .groupby(["sku_id", "market_id", "arrival_step"], as_index=False)["po_units"]
            .sum()
            .rename(columns={"arrival_step": "horizon_step", "po_units": "scheduled_receipts_units"})
        )
    else:
        po_agg = pd.DataFrame(columns=["sku_id", "market_id", "horizon_step", "scheduled_receipts_units"])

    grid = work_policy.merge(fcst_sub, on=["sku_id", "market_id"], how="inner").merge(
        po_agg, on=["sku_id", "market_id", "horizon_step"], how="left"
    )
    grid["scheduled_receipts_units"] = grid["scheduled_receipts_units"].fillna(0.0)
    grid = grid.sort_values(["sku_id", "market_id", "horizon_step"]).reset_index(drop=True)

    # Roll forward inventory week by week across the horizon
    projected_rows: list[dict[str, Any]] = []
    for (_, _), grp in grid.groupby(["sku_id", "market_id"], sort=False):
        curr_stock = float(grp["on_hand_units"].iloc[0])
        ss_units = float(grp["effective_ss_units"].iloc[0])

        for row in grp.itertuples(index=False):
            receipts = float(row.scheduled_receipts_units)
            demand = float(row.adjusted_demand_units)
            available_before_sales = curr_stock + receipts
            unmet_demand = max(0.0, demand - available_before_sales)
            ending_stock = max(0.0, available_before_sales - demand)
            below_ss = ending_stock < ss_units
            stockout_hit = unmet_demand > 0.0 or ending_stock <= 0.001

            projected_rows.append(
                {
                    "sku_id": row.sku_id,
                    "market_id": row.market_id,
                    "category": row.category,
                    "product_line": row.product_line,
                    "shade_code": row.shade_code,
                    "market_name": row.market_name,
                    "region": row.region,
                    "abc_class": row.abc_class,
                    "forecast_week": int(row.forecast_week),
                    "horizon_step": int(row.horizon_step),
                    "on_hand_units": float(row.on_hand_units),
                    "in_transit_units": float(row.in_transit_units),
                    "effective_lead_time_weeks": float(row.effective_lead_time_weeks),
                    "effective_ss_units": ss_units,
                    "baseline_forecast_units": round(float(getattr(row, forecast_col)), 2),
                    "adjusted_demand_units": round(demand, 2),
                    "scheduled_receipts_units": round(receipts, 2),
                    "projected_ending_stock": round(ending_stock, 2),
                    "unmet_demand_units": round(unmet_demand, 2),
                    "below_ss_flag": bool(below_ss),
                    "stockout_flag": bool(stockout_hit),
                    "unit_price_aed": float(row.unit_price_aed),
                    "unit_cogs_aed": float(row.unit_cogs_aed),
                }
            )
            curr_stock = ending_stock

    return pd.DataFrame(projected_rows)


def rank_shortage_risks(
    projected_df: pd.DataFrame,
    horizon_weeks: int = 8,
    order_cycle_weeks: float = 2.0,
) -> pd.DataFrame:
    """Aggregate weekly stock projections into a ranked shortage-risk table by
    lost-sales revenue exposure (AED) across the selected horizon.
    """
    sub = projected_df[projected_df["horizon_step"] <= horizon_weeks].copy()
    if sub.empty:
        return pd.DataFrame()

    ranked = (
        sub.groupby(
            [
                "sku_id",
                "market_id",
                "category",
                "product_line",
                "shade_code",
                "market_name",
                "region",
                "abc_class",
                "on_hand_units",
                "in_transit_units",
                "effective_lead_time_weeks",
                "effective_ss_units",
                "unit_price_aed",
                "unit_cogs_aed",
            ],
            as_index=False,
        )
        .agg(
            horizon_demand_units=("adjusted_demand_units", "sum"),
            horizon_receipts_units=("scheduled_receipts_units", "sum"),
            total_unmet_units=("unmet_demand_units", "sum"),
            min_projected_stock=("projected_ending_stock", "min"),
            final_projected_stock=("projected_ending_stock", "last"),
            weeks_below_ss=("below_ss_flag", "sum"),
            stockout_weeks=("stockout_flag", "sum"),
            first_stockout_week=("forecast_week", lambda s: int(s[sub.loc[s.index, "stockout_flag"]].min()) if sub.loc[s.index, "stockout_flag"].any() else np.nan),
        )
    )

    # Estimate lost sales units: direct unmet demand plus buffer shortfall when stock breaches SS
    buffer_shortfall = np.maximum(0.0, ranked["effective_ss_units"] - ranked["min_projected_stock"])
    ranked["at_risk_units"] = np.round(
        ranked["total_unmet_units"] + np.where(ranked["stockout_weeks"] > 0, 0.25 * buffer_shortfall, 0.0),
        1,
    )
    ranked["lost_sales_exposure_aed"] = np.round(ranked["at_risk_units"] * ranked["unit_price_aed"], 2)
    ranked["lost_margin_exposure_aed"] = np.round(
        ranked["at_risk_units"] * np.maximum(0.0, ranked["unit_price_aed"] - ranked["unit_cogs_aed"]),
        2,
    )

    # Recommended replenishment order to cover horizon demand + safety stock + cycle buffer minus available supply
    avg_wk_demand = ranked["horizon_demand_units"] / max(float(horizon_weeks), 1.0)
    target_cover = (
        ranked["horizon_demand_units"]
        + ranked["effective_ss_units"]
        + (avg_wk_demand * float(order_cycle_weeks))
    )
    available_supply = ranked["on_hand_units"] + ranked["in_transit_units"]
    ranked["recommended_order_units"] = np.ceil(np.maximum(0.0, target_cover - available_supply)).astype(int)
    ranked["recommended_order_cost_aed"] = np.round(ranked["recommended_order_units"] * ranked["unit_cogs_aed"], 2)

    ranked["risk_status"] = np.where(
        ranked["stockout_weeks"] > 0,
        "Stockout Risk",
        np.where(ranked["weeks_below_ss"] > 0, "Below Safety Stock", "Healthy"),
    )

    ranked = ranked.sort_values(
        ["lost_sales_exposure_aed", "stockout_weeks", "weeks_below_ss"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    ranked.insert(0, "risk_rank", np.arange(1, len(ranked) + 1))
    return ranked


def compute_what_if_order_delta(
    policy_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    open_pos_df: pd.DataFrame,
    horizon_weeks: int = 8,
    forecast_col: str = "fcst_exp_smoothing",
    promo_lift_pct: float = 0.0,
    lead_time_delta_weeks: float = 0.0,
    service_level_override: float | None = None,
) -> dict[str, float | int]:
    """Compare baseline vs. what-if scenario totals for order units, order cost (AED),
    lost-sales exposure (AED), and shortage-risk SKU-market count.
    """
    base_proj = project_weekly_stock(
        policy_df=policy_df,
        forecasts_df=forecasts_df,
        open_pos_df=open_pos_df,
        horizon_weeks=horizon_weeks,
        forecast_col=forecast_col,
        promo_lift_pct=0.0,
        lead_time_delta_weeks=0.0,
        service_level_override=None,
    )
    base_ranked = rank_shortage_risks(base_proj, horizon_weeks=horizon_weeks)

    scen_proj = project_weekly_stock(
        policy_df=policy_df,
        forecasts_df=forecasts_df,
        open_pos_df=open_pos_df,
        horizon_weeks=horizon_weeks,
        forecast_col=forecast_col,
        promo_lift_pct=promo_lift_pct,
        lead_time_delta_weeks=lead_time_delta_weeks,
        service_level_override=service_level_override,
    )
    scen_ranked = rank_shortage_risks(scen_proj, horizon_weeks=horizon_weeks)

    base_units = int(base_ranked["recommended_order_units"].sum())
    scen_units = int(scen_ranked["recommended_order_units"].sum())
    base_cost = float(base_ranked["recommended_order_cost_aed"].sum())
    scen_cost = float(scen_ranked["recommended_order_cost_aed"].sum())
    base_exposure = float(base_ranked["lost_sales_exposure_aed"].sum())
    scen_exposure = float(scen_ranked["lost_sales_exposure_aed"].sum())

    base_at_risk = int((base_ranked["risk_status"] != "Healthy").sum())
    scen_at_risk = int((scen_ranked["risk_status"] != "Healthy").sum())

    return {
        "baseline_order_units": base_units,
        "scenario_order_units": scen_units,
        "order_units_delta": scen_units - base_units,
        "order_units_delta_pct": round(((scen_units - base_units) / max(base_units, 1)) * 100.0, 2),
        "baseline_order_cost_aed": round(base_cost, 2),
        "scenario_order_cost_aed": round(scen_cost, 2),
        "order_cost_delta_aed": round(scen_cost - base_cost, 2),
        "baseline_lost_sales_aed": round(base_exposure, 2),
        "scenario_lost_sales_aed": round(scen_exposure, 2),
        "lost_sales_delta_aed": round(scen_exposure - base_exposure, 2),
        "baseline_at_risk_count": base_at_risk,
        "scenario_at_risk_count": scen_at_risk,
    }