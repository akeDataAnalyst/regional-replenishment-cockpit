from __future__ import annotations

from pathlib import Path
import pandas as pd


def recommend_planner_action(row: pd.Series | object) -> str:
    """Assign a concrete S&OE replenishment action based on stockout timing, exposure, and GIT."""
    first_wk = getattr(row, "first_stockout_week", None)
    exposure = float(getattr(row, "lost_sales_exposure_aed", 0.0))
    in_transit = float(getattr(row, "in_transit_units", 0.0))
    risk_status = str(getattr(row, "risk_status", "Healthy"))

    if risk_status == "Healthy":
        return "Maintain standard bi-weekly PO cadence"
    if (pd.notna(first_wk) and int(first_wk) <= 159) or exposure >= 3_000_000.0:
        return "Expedite air-freight split & reallocate from DXB hub"
    if in_transit > 0:
        return "Pull forward open PO arrival & lock retailer allocation"
    return "Release immediate replenishment PO & cap promo uplift"


def build_weekly_planner_brief(
    ranked_df: pd.DataFrame,
    horizon_weeks: int = 4,
    promo_lift_pct: float = 0.0,
    lead_time_delta_weeks: float = 0.0,
    service_level_override: float | None = None,
    top_n: int = 10,
) -> str:
    """Generate a plain-language, one-page Markdown Weekly Planner Brief from ranked risk results."""
    start_wk = 157
    end_wk = start_wk + int(horizon_weeks) - 1

    stockout_count = int((ranked_df["risk_status"] == "Stockout Risk").sum())
    below_ss_count = int((ranked_df["risk_status"] == "Below Safety Stock").sum())
    healthy_count = int((ranked_df["risk_status"] == "Healthy").sum())
    total_exposure = float(ranked_df["lost_sales_exposure_aed"].sum())
    total_margin_risk = float(ranked_df["lost_margin_exposure_aed"].sum())
    total_order_units = int(ranked_df["recommended_order_units"].sum())
    total_order_cost = float(ranked_df["recommended_order_cost_aed"].sum())

    sl_label = f"{service_level_override * 100:.1f}%" if service_level_override is not None else "ABC Tiered (98.5% / 96.5% / 93.0%)"
    scenario_note = (
        f"Promo Lift: `{promo_lift_pct:+.0f}%` | Lead-Time Shift: `{lead_time_delta_weeks:+.1f}w` | Target SL: `{sl_label}`"
    )

    lines = [
        "# Weekly Supply Planner Brief — NYX Gulf & Levant Replenishment",
        "",
        f"**Planning Horizon:** `{horizon_weeks}` Weeks (`Weeks {start_wk}–{end_wk}`) | **Scenario:** {scenario_note}",
        "",
        "## Executive Snapshot",
        f"- **Immediate Stockout Risks:** `{stockout_count:,}` SKU-market pairs projected to hit zero stock (`{healthy_count:,}` healthy).",
        f"- **Safety Stock Breaches:** `{below_ss_count:,}` additional pairs projected to dip below segmented safety stock buffers.",
        f"- **Lost-Sales Exposure:** `AED {total_exposure:,.2f}` gross revenue (`AED {total_margin_risk:,.2f}` gross margin at risk).",
        f"- **Recommended Replenishment Order:** `{total_order_units:,}` units (`AED {total_order_cost:,.2f}` at unit COGS).",
        "",
        f"## Top {min(top_n, len(ranked_df))} Priority Shortage Risks & Recommended Actions",
        "",
        "| Rank | SKU & Shade | Market | ABC | On-Hand / GIT | Stockout Wk | Exposure (AED) | Order Qty | Planner Action |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for row in ranked_df.head(top_n).itertuples(index=False):
        wk_str = f"W{int(row.first_stockout_week)}" if pd.notna(row.first_stockout_week) else "Buffer Dip"
        action = recommend_planner_action(row)
        lines.append(
            f"| {row.risk_rank} | `{row.sku_id}` ({row.product_line} - {row.shade_code}) | {row.market_name} | "
            f"{row.abc_class} | {int(row.on_hand_units):,} / {int(row.in_transit_units):,} | {wk_str} | "
            f"{row.lost_sales_exposure_aed:,.2f} | {int(row.recommended_order_units):,} | {action} |"
        )

    lines.extend(
        [
            "",
            "## Cross-Functional S&OE Escalations This Week",
            "- **Commercial / Marketing:** Freeze unbuffered promotional boosts on Top-10 Class A lip and face shades until inbound POs clear customs.",
            "- **Logistics / 3PL:** Prioritize customs clearance and air-freight split shipments into high-exposure Gulf and Levant nodes.",
            "- **Upstream Plant Supply:** Confirm production slots for hero shades where cumulative horizon demand exceeds current on-hand plus open POs.",
        ]
    )
    return "\n".join(lines)


def save_weekly_planner_brief(brief_markdown: str, output_path: str | Path = "docs/weekly_planner_brief.md") -> Path:
    """Persist the generated Markdown brief to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(brief_markdown, encoding="utf-8")
    return out