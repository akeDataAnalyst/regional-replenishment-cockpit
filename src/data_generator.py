from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def load_params(config_path: str | Path = "config/planning_params.yaml") -> dict[str, Any]:
    """Load project planning parameters from YAML."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_sku_master(params: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    """Create ~800 NYX SKUs across Lip, Eye, and Face categories with shade variants."""
    total_skus = int(params["catalog"]["total_skus"])
    cat_cfg = params["catalog"]["categories"]

    product_lines = {
        "Lip": ["Butter Gloss", "Fat Oil Lip Drip", "Lip Lingerie XXL", "Shine Loud"],
        "Eye": ["Epic Ink Liner", "Control Freak Brow", "Ultimate Shadow", "Worth The Hype"],
        "Face": ["Can't Stop Won't Stop", "Bare With Me Serum", "HD Finishing Powder", "Born To Glow"],
    }
    shade_families = {
        "Lip": ["Praline", "Crème Brûlée", "Supermodel", "That's The Point", "Rosewood", "Berry Sorbet"],
        "Eye": ["Pitch Black", "Espresso", "Warm Taupe", "Bronze Goddess", "Charcoal", "Soft Brown"],
        "Face": ["Alabaster", "Fair Neutral", "Warm Sand", "Golden Honey", "Soft Tan", "Rich Mocha"],
    }

    cat_names = list(cat_cfg.keys())
    raw_counts = [int(round(total_skus * cat_cfg[c]["share"])) for c in cat_names]
    raw_counts[-1] += total_skus - sum(raw_counts)

    rows: list[dict[str, Any]] = []
    sku_counter = 1

    for category, count in zip(cat_names, raw_counts):
        c_params = cat_cfg[category]
        price_low, price_high = c_params["unit_price_aed_range"]
        cogs_ratio = float(c_params["unit_cogs_ratio"])
        lines = product_lines[category]
        shades = shade_families[category]

        shade_ranks = np.arange(1, count + 1)
        pareto_weight = rng.pareto(a=1.6, size=count) + 0.25
        pareto_weight = pareto_weight / np.median(pareto_weight)

        is_npi = rng.random(count) < 0.10
        launch_week = np.where(is_npi, rng.integers(125, 150, size=count), 1)

        prices = np.round(rng.uniform(price_low, price_high, size=count), 2)
        cogs = np.round(prices * cogs_ratio, 2)

        for idx in range(count):
            line_name = lines[idx % len(lines)]
            shade_base = shades[idx % len(shades)]
            shade_code = f"{category[:1].upper()}{100 + (idx % 900)}-{shade_base[:3].upper()}"
            sku_id = f"NYX-{sku_counter:04d}"
            sku_counter += 1

            rows.append(
                {
                    "sku_id": sku_id,
                    "category": category,
                    "product_line": line_name,
                    "shade_name": f"{shade_base} #{shade_ranks[idx]}",
                    "shade_code": shade_code,
                    "unit_price_aed": float(prices[idx]),
                    "unit_cogs_aed": float(cogs[idx]),
                    "base_weekly_units": float(round(28.0 * pareto_weight[idx], 2)),
                    "is_npi": bool(is_npi[idx]),
                    "launch_week": int(launch_week[idx]),
                }
            )

    return pd.DataFrame(rows)


def generate_weekly_demand_and_fulfillment(
    sku_master: pd.DataFrame,
    markets_df: pd.DataFrame,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate 156 weeks of demand, seasonality, promos, launches, and fulfillment metrics."""
    n_weeks = int(params["project"]["history_weeks"])
    seasons = params["seasonality_and_events"]

    ramadan_weeks = set(int(w) for w in seasons["ramadan_eid_weeks"])
    ramadan_uplift = float(seasons["ramadan_eid_uplift"])

    bts_weeks = set(int(w) for w in seasons["back_to_school_weeks"])
    bts_uplift = float(seasons["back_to_school_uplift"])

    wf_weeks = set(int(w) for w in seasons["white_friday_weeks"])
    wf_uplift = float(seasons["white_friday_uplift"])

    promo_prob = float(seasons["promo_probability_per_week"])
    promo_low, promo_high = seasons["promo_uplift_range"]

    disruption_prob = float(seasons["disruption_probability_per_week"])
    disruption_mult = float(seasons["disruption_lead_time_multiplier"])

    n_skus = len(sku_master)
    n_markets = len(markets_df)
    total_rows = n_skus * n_markets * n_weeks

    sku_rep = pd.DataFrame(
        np.repeat(sku_master.values, n_markets * n_weeks, axis=0),
        columns=sku_master.columns,
    )
    for col in ["unit_price_aed", "unit_cogs_aed", "base_weekly_units"]:
        sku_rep[col] = sku_rep[col].astype(float)
    sku_rep["is_npi"] = sku_rep["is_npi"].astype(bool)
    sku_rep["launch_week"] = sku_rep["launch_week"].astype(int)

    mkt_tiled = pd.DataFrame(
        np.tile(np.repeat(markets_df.values, n_weeks, axis=0), (n_skus, 1)),
        columns=markets_df.columns,
    )
    for col in ["demand_weight", "base_lead_time_weeks", "lead_time_std_weeks", "target_fill_rate"]:
        mkt_tiled[col] = mkt_tiled[col].astype(float)

    week_num = np.tile(np.arange(1, n_weeks + 1), n_skus * n_markets)
    week_of_year = ((week_num - 1) % 52) + 1

    regional_scale = mkt_tiled["demand_weight"].to_numpy() * n_markets
    demand = sku_rep["base_weekly_units"].to_numpy() * regional_scale

    season_mult = np.ones(total_rows, dtype=float)
    season_mult = np.where(np.isin(week_of_year, list(ramadan_weeks)), season_mult * ramadan_uplift, season_mult)
    season_mult = np.where(np.isin(week_of_year, list(bts_weeks)), season_mult * bts_uplift, season_mult)
    season_mult = np.where(np.isin(week_of_year, list(wf_weeks)), season_mult * wf_uplift, season_mult)

    launch_wk = sku_rep["launch_week"].to_numpy()
    is_npi_arr = sku_rep["is_npi"].to_numpy()
    weeks_since_launch = week_num - launch_wk
    npi_mult = np.ones(total_rows, dtype=float)
    npi_mult = np.where(is_npi_arr & (weeks_since_launch < 0), 0.0, npi_mult)
    npi_mult = np.where(
        is_npi_arr & (weeks_since_launch >= 0) & (weeks_since_launch < 4),
        0.35 + 0.20 * np.maximum(weeks_since_launch, 0),
        npi_mult,
    )

    promo_flag = rng.random(total_rows) < promo_prob
    promo_lift = rng.uniform(promo_low, promo_high, size=total_rows)
    promo_mult = np.where(promo_flag, promo_lift, 1.0)

    noise = rng.normal(loc=1.0, scale=0.18, size=total_rows)
    noise = np.clip(noise, 0.35, 2.20)

    ordered_units = np.rint(np.maximum(0.0, demand * season_mult * npi_mult * promo_mult * noise)).astype(int)

    disruption_flag = rng.random(total_rows) < disruption_prob
    effective_lt = mkt_tiled["base_lead_time_weeks"].to_numpy() * np.where(disruption_flag, disruption_mult, 1.0)
    realized_lt = np.maximum(
        1.0,
        effective_lt + rng.normal(0.0, mkt_tiled["lead_time_std_weeks"].to_numpy() * 0.5, size=total_rows),
    )

    base_fill = np.where(disruption_flag, 0.78, np.where(promo_flag, 0.91, 0.975))
    fill_ratio = np.clip(base_fill + rng.normal(0.0, 0.03, size=total_rows), 0.50, 1.00)
    shipped_units = np.minimum(ordered_units, np.rint(ordered_units * fill_ratio).astype(int))
    on_time_flag = (~disruption_flag) & (fill_ratio >= 0.95)

    return pd.DataFrame(
        {
            "week": week_num,
            "week_of_year": week_of_year,
            "sku_id": sku_rep["sku_id"].to_numpy(),
            "category": sku_rep["category"].to_numpy(),
            "product_line": sku_rep["product_line"].to_numpy(),
            "shade_code": sku_rep["shade_code"].to_numpy(),
            "market_id": mkt_tiled["market_id"].to_numpy(),
            "market_name": mkt_tiled["market_name"].to_numpy(),
            "region": mkt_tiled["region"].to_numpy(),
            "unit_price_aed": sku_rep["unit_price_aed"].to_numpy(),
            "unit_cogs_aed": sku_rep["unit_cogs_aed"].to_numpy(),
            "promo_flag": promo_flag,
            "disruption_flag": disruption_flag,
            "realized_lead_time_weeks": np.round(realized_lt, 2),
            "ordered_units": ordered_units,
            "shipped_units": shipped_units,
            "on_time_flag": on_time_flag,
        }
    )


def generate_inventory_and_open_pos(
    weekly_df: pd.DataFrame,
    markets_df: pd.DataFrame,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build realistic starting inventory snapshots and multi-week open POs so ~15% of pairs
    face true stockout risk, ~20% dip below safety stock, and ~65% remain healthy.
    """
    recent_4w = (
        weekly_df[weekly_df["week"] > (weekly_df["week"].max() - 4)]
        .groupby(["sku_id", "market_id"], as_index=False)
        .agg(
            recent_avg_weekly_demand=("ordered_units", "mean"),
            unit_price_aed=("unit_price_aed", "first"),
            unit_cogs_aed=("unit_cogs_aed", "first"),
            category=("category", "first"),
            product_line=("product_line", "first"),
            shade_code=("shade_code", "first"),
            market_name=("market_name", "first"),
            region=("region", "first"),
        )
    )

    inv_df = recent_4w.merge(
        markets_df[["market_id", "base_lead_time_weeks", "lead_time_std_weeks", "target_fill_rate"]],
        on="market_id",
        how="left",
    )

    n_rows = len(inv_df)
    horizon = int(params["project"]["projection_horizon_weeks"])
    disruption_prob = float(params["seasonality_and_events"]["disruption_probability_per_week"])

    regime = rng.choice(["distressed", "tight", "healthy"], size=n_rows, p=[0.15, 0.20, 0.65])
    cover_weeks = np.where(
        regime == "distressed",
        rng.uniform(0.6, 2.2, size=n_rows),
        np.where(regime == "tight", rng.uniform(2.3, 4.2, size=n_rows), rng.uniform(4.0, 7.5, size=n_rows)),
    )

    inv_df["on_hand_units"] = np.rint(
        np.maximum(5.0, inv_df["recent_avg_weekly_demand"].to_numpy() * cover_weeks)
    ).astype(int)

    po_rows: list[dict[str, Any]] = []
    in_transit_totals = np.zeros(n_rows, dtype=int)
    po_counter = 1

    for idx, row in inv_df.iterrows():
        wk_demand = float(row["recent_avg_weekly_demand"])
        reg = regime[idx]
        if reg == "healthy":
            po_waves = [(2, 2.2), (6, 2.5)]
        elif reg == "tight":
            po_waves = [(3, 1.8), (7, 2.0)]
        else:
            po_waves = [(4, 1.4)]

        pair_transit = 0
        for sched_week, mult in po_waves:
            if sched_week <= horizon:
                qty = int(max(5, round(wk_demand * mult * rng.uniform(0.85, 1.15))))
                delayed = bool(rng.random() < (disruption_prob * (4.0 if reg == "distressed" else 1.5)))
                arrival_week = min(horizon + 2, sched_week + (2 if delayed else 0))
                po_rows.append(
                    {
                        "po_id": f"PO-{po_counter:05d}",
                        "sku_id": row["sku_id"],
                        "market_id": row["market_id"],
                        "scheduled_arrival_week": sched_week,
                        "expected_arrival_week": arrival_week,
                        "po_units": qty,
                        "is_delayed": delayed,
                    }
                )
                po_counter += 1
                pair_transit += qty

        in_transit_totals[idx] = pair_transit

    inv_df["in_transit_units"] = in_transit_totals
    open_pos_df = pd.DataFrame(po_rows)
    return inv_df, open_pos_df


def run_data_generation(config_path: str | Path = "config/planning_params.yaml") -> dict[str, Path]:
    """Generate and persist all raw datasets to data/raw/."""
    params = load_params(config_path)
    rng = np.random.default_rng(int(params["project"]["random_seed"]))

    markets_df = pd.DataFrame(params["markets"])
    sku_master = generate_sku_master(params, rng)
    weekly_demand = generate_weekly_demand_and_fulfillment(sku_master, markets_df, params, rng)
    inventory_snap, open_pos = generate_inventory_and_open_pos(weekly_demand, markets_df, params, rng)

    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "sku_master": raw_dir / "sku_master.parquet",
        "weekly_demand": raw_dir / "weekly_demand.parquet",
        "current_inventory": raw_dir / "current_inventory.parquet",
        "open_pos": raw_dir / "open_pos.parquet",
    }

    sku_master.to_parquet(paths["sku_master"], index=False)
    weekly_demand.to_parquet(paths["weekly_demand"], index=False)
    inventory_snap.to_parquet(paths["current_inventory"], index=False)
    open_pos.to_parquet(paths["open_pos"], index=False)

    return paths


if __name__ == "__main__":
    created = run_data_generation()
    for name, path in created.items():
        print(f"Saved {name}: {path}")
