from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


def service_level_to_z(service_level: float) -> float:
    """Convert a cycle service level in (0.5, 0.9999) to a standard normal z-score."""
    if not (0.5 < service_level < 1.0):
        raise ValueError(f"service_level must be strictly between 0.5 and 1.0, got {service_level}")
    return float(norm.ppf(service_level))


def compute_basic_safety_stock(
    demand_std: float | np.ndarray | pd.Series,
    lead_time_weeks: float | np.ndarray | pd.Series,
    z_score: float | np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute basic safety stock assuming fixed lead time: SS = z * sigma_d * sqrt(L)."""
    z_arr = np.asarray(z_score, dtype=float)
    sigma_d = np.maximum(0.0, np.asarray(demand_std, dtype=float))
    lt_weeks = np.maximum(0.0, np.asarray(lead_time_weeks, dtype=float))

    if np.any(z_arr < 0.0):
        raise ValueError("z_score must be non-negative")

    return z_arr * sigma_d * np.sqrt(lt_weeks)


def compute_full_safety_stock(
    avg_demand: float | np.ndarray | pd.Series,
    demand_std: float | np.ndarray | pd.Series,
    avg_lead_time_weeks: float | np.ndarray | pd.Series,
    lead_time_std_weeks: float | np.ndarray | pd.Series,
    z_score: float | np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute safety stock accounting for both demand and lead-time variability:

    SS = z * sqrt(L_bar * sigma_d^2 + d_bar^2 * sigma_L^2)
    where d_bar and sigma_d are weekly demand mean and std dev, and
    L_bar and sigma_L are lead time mean and std dev in weeks.
    """
    z_arr = np.asarray(z_score, dtype=float)
    d_bar = np.maximum(0.0, np.asarray(avg_demand, dtype=float))
    sigma_d = np.maximum(0.0, np.asarray(demand_std, dtype=float))
    lt_bar = np.maximum(0.0, np.asarray(avg_lead_time_weeks, dtype=float))
    sigma_lt = np.maximum(0.0, np.asarray(lead_time_std_weeks, dtype=float))

    if np.any(z_arr < 0.0):
        raise ValueError("z_score must be non-negative")

    variance_under_lt = (lt_bar * (sigma_d**2)) + ((d_bar**2) * (sigma_lt**2))
    return z_arr * np.sqrt(np.maximum(0.0, variance_under_lt))


def compute_reorder_point(
    avg_weekly_demand: float | np.ndarray | pd.Series,
    lead_time_weeks: float | np.ndarray | pd.Series,
    safety_stock: float | np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute reorder point in units: ROP = (d_bar * L) + SS."""
    d_bar = np.maximum(0.0, np.asarray(avg_weekly_demand, dtype=float))
    lt_weeks = np.maximum(0.0, np.asarray(lead_time_weeks, dtype=float))
    ss = np.maximum(0.0, np.asarray(safety_stock, dtype=float))
    return (d_bar * lt_weeks) + ss


def assign_abc_classification(
    sku_value_df: pd.DataFrame,
    value_col: str = "annual_revenue_aed",
    a_cutoff: float = 0.80,
    b_cutoff: float = 0.95,
) -> pd.DataFrame:
    """Classify rows into A, B, and C tiers based on cumulative share of `value_col`."""
    if value_col not in sku_value_df.columns:
        raise ValueError(f"Missing value_col '{value_col}' in DataFrame")
    if not (0.0 < a_cutoff < b_cutoff <= 1.0):
        raise ValueError("Expected 0.0 < a_cutoff < b_cutoff <= 1.0")

    df = sku_value_df.copy()
    total_val = float(df[value_col].clip(lower=0.0).sum())

    if total_val <= 0.0:
        df["abc_share"] = 1.0 / max(len(df), 1)
        df["cum_abc_share"] = 1.0
        df["abc_class"] = "C"
        return df

    df = df.sort_values(value_col, ascending=False).reset_index(drop=True)
    df["abc_share"] = df[value_col].clip(lower=0.0) / total_val
    df["cum_abc_share"] = df["abc_share"].cumsum()

    # Assign 'A' to items needed to cross `a_cutoff`, 'B' up to `b_cutoff`, else 'C'
    prev_cum = df["cum_abc_share"].shift(1, fill_value=0.0)
    conditions = [
        prev_cum < a_cutoff,
        prev_cum < b_cutoff,
    ]
    df["abc_class"] = np.select(conditions, ["A", "B"], default="C")
    return df


def build_inventory_policy_table(
    inventory_df: pd.DataFrame,
    forecast_summary_df: pd.DataFrame,
    params: dict[str, Any],
) -> pd.DataFrame:
    """Combine inventory snapshots, 12-week demand stats, and ABC tiers to compute
    both naive (flat buffer) and segmented (basic + full safety stock) policies.
    """
    abc_cfg = params["abc_policy"]
    naive_weeks = float(params["naive_benchmark"]["fixed_buffer_weeks"])

    merged = inventory_df.merge(forecast_summary_df, on=["sku_id", "market_id"], how="left")
    merged["demand_mean_12w"] = merged["demand_mean_12w"].fillna(merged["recent_avg_weekly_demand"]).clip(lower=0.0)
    merged["demand_std_12w"] = merged["demand_std_12w"].fillna(0.0).clip(lower=0.0)

    # Estimate annualized revenue in AED across the 156-week baseline scaled to 52 weeks
    merged["annual_est_revenue_aed"] = merged["demand_mean_12w"] * 52.0 * merged["unit_price_aed"]

    # Classify ABC at the SKU-market level
    merged = assign_abc_classification(
        merged,
        value_col="annual_est_revenue_aed",
        a_cutoff=float(abc_cfg["A"]["revenue_cutoff"]),
        b_cutoff=float(abc_cfg["B"]["revenue_cutoff"]),
    )

    z_map = {
        "A": float(abc_cfg["A"]["z_score"]),
        "B": float(abc_cfg["B"]["z_score"]),
        "C": float(abc_cfg["C"]["z_score"]),
    }
    target_sl_map = {
        "A": float(abc_cfg["A"]["service_level_target"]),
        "B": float(abc_cfg["B"]["service_level_target"]),
        "C": float(abc_cfg["C"]["service_level_target"]),
    }

    merged["target_service_level"] = merged["abc_class"].map(target_sl_map).astype(float)
    merged["z_score"] = merged["abc_class"].map(z_map).astype(float)

    d_bar = merged["demand_mean_12w"].to_numpy(dtype=float)
    sigma_d = merged["demand_std_12w"].to_numpy(dtype=float)
    lt_bar = merged["base_lead_time_weeks"].to_numpy(dtype=float)
    sigma_lt = merged["lead_time_std_weeks"].to_numpy(dtype=float)
    z_vec = merged["z_score"].to_numpy(dtype=float)

    # Naive policy: fixed buffer weeks across all SKUs
    merged["naive_ss_units"] = np.round(d_bar * naive_weeks, 2)
    merged["naive_rop_units"] = np.round((d_bar * lt_bar) + merged["naive_ss_units"], 2)

    # Segmented basic SS (demand variance only over lead time)
    merged["basic_ss_units"] = np.round(compute_basic_safety_stock(sigma_d, lt_bar, z_vec), 2)

    # Segmented full SS (demand + lead-time variance)
    merged["full_ss_units"] = np.round(
        compute_full_safety_stock(d_bar, sigma_d, lt_bar, sigma_lt, z_vec),
        2,
    )
    merged["segmented_rop_units"] = np.round(compute_reorder_point(d_bar, lt_bar, merged["full_ss_units"]), 2)

    # Days of supply (DOS) based on on-hand + in-transit inventory vs. daily demand
    daily_demand = np.maximum(d_bar / 7.0, 1e-6)
    total_available = merged["on_hand_units"] + merged["in_transit_units"]
    merged["current_dos_days"] = np.round(total_available / daily_demand, 1)
    merged["target_ss_dos_days"] = np.round(merged["full_ss_units"] / daily_demand, 1)
    merged["naive_ss_dos_days"] = np.round(merged["naive_ss_units"] / daily_demand, 1)
    merged["full_ss_value_aed"] = np.round(merged["full_ss_units"] * merged["unit_cogs_aed"], 2)
    merged["naive_ss_value_aed"] = np.round(merged["naive_ss_units"] * merged["unit_cogs_aed"], 2)

    return merged


def compare_naive_vs_segmented_policy(policy_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize trade-offs between the naive flat-buffer policy and segmented safety stock."""
    required = {
        "abc_class",
        "target_service_level",
        "naive_ss_units",
        "full_ss_units",
        "naive_ss_value_aed",
        "full_ss_value_aed",
        "naive_ss_dos_days",
        "target_ss_dos_days",
    }
    missing = required - set(policy_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in policy_df: {sorted(missing)}")

    # Approximate achieved cycle service level under naive buffer using normal CDF
    # z_naive = (naive_ss_units) / sqrt(L_bar * sigma_d^2 + d_bar^2 * sigma_lt^2)
    denom = np.sqrt(
        np.maximum(
            (policy_df["base_lead_time_weeks"] * (policy_df["demand_std_12w"] ** 2))
            + ((policy_df["demand_mean_12w"] ** 2) * (policy_df["lead_time_std_weeks"] ** 2)),
            1e-6,
        )
    )
    z_naive = policy_df["naive_ss_units"] / denom
    est_naive_sl = norm.cdf(z_naive)

    work = policy_df.copy()
    work["est_naive_sl"] = est_naive_sl

    summary = (
        work.groupby("abc_class", as_index=False)
        .agg(
            sku_market_pairs=("sku_id", "count"),
            avg_naive_sl_pct=("est_naive_sl", lambda s: round(float(s.mean() * 100), 2)),
            avg_segmented_sl_pct=("target_service_level", lambda s: round(float(s.mean() * 100), 2)),
            naive_ss_units=("naive_ss_units", "sum"),
            segmented_ss_units=("full_ss_units", "sum"),
            naive_ss_cost_aed=("naive_ss_value_aed", "sum"),
            segmented_ss_cost_aed=("full_ss_value_aed", "sum"),
            avg_naive_ss_dos=("naive_ss_dos_days", "mean"),
            avg_segmented_ss_dos=("target_ss_dos_days", "mean"),
        )
        .sort_values("abc_class")
        .round(2)
    )
    summary["ss_cost_delta_aed"] = (summary["segmented_ss_cost_aed"] - summary["naive_ss_cost_aed"]).round(2)
    return summary