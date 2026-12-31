from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.projection_engine import (
    compute_what_if_order_delta,
    project_weekly_stock,
    rank_shortage_risks,
)


def _sample_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    policy_df = pd.DataFrame(
        {
            "sku_id": ["NYX-0001", "NYX-0002"],
            "market_id": ["DXB_UAE", "DXB_UAE"],
            "category": ["Lip", "Face"],
            "product_line": ["Butter Gloss", "Can't Stop Won't Stop"],
            "shade_code": ["L101-PRA", "F102-ALA"],
            "market_name": ["UAE (Dubai Hub)", "UAE (Dubai Hub)"],
            "region": ["Gulf", "Gulf"],
            "abc_class": ["A", "B"],
            "on_hand_units": [120.0, 400.0],
            "in_transit_units": [50.0, 100.0],
            "demand_mean_12w": [100.0, 40.0],
            "demand_std_12w": [20.0, 8.0],
            "base_lead_time_weeks": [3.0, 3.0],
            "lead_time_std_weeks": [0.5, 0.5],
            "full_ss_units": [80.0, 30.0],
            "unit_price_aed": [50.0, 75.0],
            "unit_cogs_aed": [16.0, 25.0],
        }
    )

    fcst_rows = []
    for step in range(1, 5):
        fcst_rows.append(
            {
                "sku_id": "NYX-0001",
                "market_id": "DXB_UAE",
                "forecast_week": 156 + step,
                "horizon_step": step,
                "fcst_exp_smoothing": 100.0,
            }
        )
        fcst_rows.append(
            {
                "sku_id": "NYX-0002",
                "market_id": "DXB_UAE",
                "forecast_week": 156 + step,
                "horizon_step": step,
                "fcst_exp_smoothing": 40.0,
            }
        )
    forecasts_df = pd.DataFrame(fcst_rows)

    open_pos_df = pd.DataFrame(
        {
            "po_id": ["PO-00001"],
            "sku_id": ["NYX-0001"],
            "market_id": ["DXB_UAE"],
            "scheduled_arrival_week": [158],
            "expected_arrival_week": [158],
            "po_units": [50],
            "is_delayed": [False],
        }
    )
    return policy_df, forecasts_df, open_pos_df


def test_project_weekly_stock_detects_shortage_and_receipts() -> None:
    policy_df, forecasts_df, open_pos_df = _sample_inputs()
    proj = project_weekly_stock(policy_df, forecasts_df, open_pos_df, horizon_weeks=4)

    nyx1 = proj[proj["sku_id"] == "NYX-0001"].sort_values("horizon_step")
    assert len(nyx1) == 4
    # Week 1 (157): start 120, receipts 0, demand 100 -> ending 20 (< SS 80)
    assert np.isclose(nyx1.iloc[0]["projected_ending_stock"], 20.0)
    assert bool(nyx1.iloc[0]["below_ss_flag"]) is True
    # Week 2 (158): start 20 + receipt 50 - demand 100 -> unmet 30, ending 0
    assert np.isclose(nyx1.iloc[1]["unmet_demand_units"], 30.0)
    assert bool(nyx1.iloc[1]["stockout_flag"]) is True


def test_rank_shortage_risks_orders_by_lost_sales_exposure() -> None:
    policy_df, forecasts_df, open_pos_df = _sample_inputs()
    proj = project_weekly_stock(policy_df, forecasts_df, open_pos_df, horizon_weeks=4)
    ranked = rank_shortage_risks(proj, horizon_weeks=4)

    assert len(ranked) == 2
    assert ranked.iloc[0]["sku_id"] == "NYX-0001"
    assert ranked.iloc[0]["risk_rank"] == 1
    assert ranked.iloc[0]["lost_sales_exposure_aed"] > ranked.iloc[1]["lost_sales_exposure_aed"]
    assert ranked.iloc[0]["recommended_order_units"] > 0


def test_what_if_promo_lift_increases_recommended_order_units() -> None:
    policy_df, forecasts_df, open_pos_df = _sample_inputs()
    delta = compute_what_if_order_delta(
        policy_df=policy_df,
        forecasts_df=forecasts_df,
        open_pos_df=open_pos_df,
        horizon_weeks=4,
        promo_lift_pct=40.0,
        lead_time_delta_weeks=1.0,
        service_level_override=0.99,
    )

    assert delta["scenario_order_units"] > delta["baseline_order_units"]
    assert delta["order_units_delta"] > 0
    assert delta["scenario_order_cost_aed"] > delta["baseline_order_cost_aed"]


def test_invalid_horizon_or_promo_raises() -> None:
    policy_df, forecasts_df, open_pos_df = _sample_inputs()
    with pytest.raises(ValueError):
        project_weekly_stock(policy_df, forecasts_df, open_pos_df, horizon_weeks=0)
    with pytest.raises(ValueError):
        project_weekly_stock(policy_df, forecasts_df, open_pos_df, horizon_weeks=4, promo_lift_pct=-95.0)