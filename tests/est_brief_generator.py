from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.brief_generator import (
    build_weekly_planner_brief,
    recommend_planner_action,
    save_weekly_planner_brief,
)


def _sample_ranked_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "risk_rank": 1,
                "sku_id": "NYX-0721",
                "product_line": "Can't Stop Won't Stop",
                "shade_code": "F244-ALA",
                "market_id": "DXB_UAE",
                "market_name": "UAE (Dubai Hub)",
                "abc_class": "A",
                "risk_status": "Stockout Risk",
                "on_hand_units": 12000.0,
                "in_transit_units": 5000.0,
                "first_stockout_week": 158.0,
                "lost_sales_exposure_aed": 4_250_000.0,
                "lost_margin_exposure_aed": 2_805_000.0,
                "recommended_order_units": 48000,
                "recommended_order_cost_aed": 1_152_000.0,
            },
            {
                "risk_rank": 2,
                "sku_id": "NYX-0359",
                "product_line": "Ultimate Shadow",
                "shade_code": "E122-CHA",
                "market_id": "RUH_KSA",
                "market_name": "Saudi Arabia",
                "abc_class": "A",
                "risk_status": "Stockout Risk",
                "on_hand_units": 8500.0,
                "in_transit_units": 6200.0,
                "first_stockout_week": 161.0,
                "lost_sales_exposure_aed": 1_120_000.0,
                "lost_margin_exposure_aed": 784_000.0,
                "recommended_order_units": 19500,
                "recommended_order_cost_aed": 370_500.0,
            },
            {
                "risk_rank": 3,
                "sku_id": "NYX-0137",
                "product_line": "Butter Gloss",
                "shade_code": "L236-ROS",
                "market_id": "AMM_JOR",
                "market_name": "Jordan",
                "abc_class": "B",
                "risk_status": "Below Safety Stock",
                "on_hand_units": 900.0,
                "in_transit_units": 0.0,
                "first_stockout_week": float("nan"),
                "lost_sales_exposure_aed": 0.0,
                "lost_margin_exposure_aed": 0.0,
                "recommended_order_units": 2400,
                "recommended_order_cost_aed": 36_000.0,
            },
            {
                "risk_rank": 4,
                "sku_id": "NYX-0512",
                "product_line": "Epic Ink Liner",
                "shade_code": "E101-PIT",
                "market_id": "KWI_KWT",
                "market_name": "Kuwait",
                "abc_class": "C",
                "risk_status": "Healthy",
                "on_hand_units": 2500.0,
                "in_transit_units": 1200.0,
                "first_stockout_week": float("nan"),
                "lost_sales_exposure_aed": 0.0,
                "lost_margin_exposure_aed": 0.0,
                "recommended_order_units": 0,
                "recommended_order_cost_aed": 0.0,
            },
        ]
    )


def test_recommend_planner_action_rules() -> None:
    df = _sample_ranked_df()
    actions = [recommend_planner_action(r) for r in df.itertuples(index=False)]

    # Row 0: Week 158 stockout + AED 4.25M exposure -> air-freight / DXB reallocation
    assert "Expedite air-freight split" in actions[0]
    # Row 1: Week 161 stockout, exposure < 3M, GIT > 0 -> pull forward open PO
    assert "Pull forward open PO arrival" in actions[1]
    # Row 2: Below Safety Stock with 0 GIT -> release immediate replenishment PO
    assert "Release immediate replenishment PO" in actions[2]
    # Row 3: Healthy -> maintain standard cadence
    assert "Maintain standard bi-weekly PO cadence" in actions[3]


def test_build_weekly_planner_brief_contains_metrics_and_table() -> None:
    df = _sample_ranked_df()
    brief = build_weekly_planner_brief(
        ranked_df=df,
        horizon_weeks=6,
        promo_lift_pct=20.0,
        lead_time_delta_weeks=0.5,
        service_level_override=0.985,
        top_n=3,
    )

    assert "# Weekly Supply Planner Brief" in brief
    assert "`6` Weeks (`Weeks 157–162`)" in brief
    assert "Promo Lift: `+20%`" in brief
    assert "Lead-Time Shift: `+0.5w`" in brief
    assert "Target SL: `98.5%`" in brief
    assert "`2` SKU-market pairs projected to hit zero stock" in brief
    assert "`1` additional pairs projected to dip below" in brief
    assert "AED 5,370,000.00" in brief
    assert "`NYX-0721`" in brief
    assert "`NYX-0359`" in brief
    assert "`NYX-0137`" in brief
    assert "`NYX-0512`" not in brief  # excluded by top_n=3


def test_save_weekly_planner_brief_writes_markdown_file(tmp_path: Path) -> None:
    df = _sample_ranked_df()
    brief = build_weekly_planner_brief(df, horizon_weeks=4)
    target = tmp_path / "nested" / "weekly_planner_brief.md"

    saved_path = save_weekly_planner_brief(brief, output_path=target)
    assert saved_path.exists()
    content = saved_path.read_text(encoding="utf-8")
    assert "UAE (Dubai Hub)" in content
    assert "Cross-Functional S&OE Escalations This Week" in content
