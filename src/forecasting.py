from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def _to_float_array(values: Iterable[float] | pd.Series | np.ndarray) -> np.ndarray:
    """Convert an input sequence or Series into a 1D float64 NumPy array."""
    arr = np.asarray(list(values) if not isinstance(values, (pd.Series, np.ndarray)) else values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D series, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Input series must not be empty")
    return arr


def moving_average_forecast(
    history: Iterable[float] | pd.Series | np.ndarray,
    window: int = 4,
    horizon: int = 1,
) -> np.ndarray:
    """Compute a flat multi-step forecast using the trailing `window` mean."""
    if window < 1:
        raise ValueError("window must be at least 1")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")

    arr = _to_float_array(history)
    effective_window = min(window, arr.size)
    avg_val = float(np.mean(arr[-effective_window:]))
    return np.full(shape=horizon, fill_value=max(0.0, avg_val), dtype=float)


def exponential_smoothing_forecast(
    history: Iterable[float] | pd.Series | np.ndarray,
    alpha: float = 0.3,
    horizon: int = 1,
) -> np.ndarray:
    """Compute simple exponential smoothing level and project it flat over `horizon` steps."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0.0, 1.0]")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")

    arr = _to_float_array(history)
    level = float(arr[0])
    for val in arr[1:]:
        level = alpha * float(val) + (1.0 - alpha) * level
    return np.full(shape=horizon, fill_value=max(0.0, level), dtype=float)


def seasonal_naive_forecast(
    history: Iterable[float] | pd.Series | np.ndarray,
    season_length: int = 52,
    horizon: int = 1,
) -> np.ndarray:
    """Repeat the prior seasonal cycle (`season_length` steps back) across `horizon` steps."""
    if season_length < 1:
        raise ValueError("season_length must be at least 1")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")

    arr = _to_float_array(history)
    n = arr.size
    forecasts = np.empty(shape=horizon, dtype=float)

    for step in range(horizon):
        # Map horizon step `step` (0-indexed) to the corresponding prior-season index
        offset_from_end = season_length - (step % season_length)
        idx = n - offset_from_end
        if idx < 0:
            # Fallback if series is shorter than one full season
            idx = step % n
        forecasts[step] = max(0.0, float(arr[idx]))

    return forecasts


def wmape(
    actual: Iterable[float] | pd.Series | np.ndarray,
    forecast: Iterable[float] | pd.Series | np.ndarray,
) -> float:
    """Weighted Mean Absolute Percentage Error: sum(|actual - forecast|) / sum(|actual|)."""
    act = _to_float_array(actual)
    fcst = _to_float_array(forecast)
    if act.shape != fcst.shape:
        raise ValueError(f"Shape mismatch between actual {act.shape} and forecast {fcst.shape}")

    denom = float(np.sum(np.abs(act)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(np.abs(act - fcst)) / denom)


def forecast_bias(
    actual: Iterable[float] | pd.Series | np.ndarray,
    forecast: Iterable[float] | pd.Series | np.ndarray,
) -> float:
    """Relative forecast bias: sum(forecast - actual) / sum(|actual|).

    Positive values indicate over-forecasting (excess stock risk);
    negative values indicate under-forecasting (shortage risk).
    """
    act = _to_float_array(actual)
    fcst = _to_float_array(forecast)
    if act.shape != fcst.shape:
        raise ValueError(f"Shape mismatch between actual {act.shape} and forecast {fcst.shape}")

    denom = float(np.sum(np.abs(act)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(fcst - act) / denom)


def generate_rolling_forecasts(
    weekly_df: pd.DataFrame,
    target_col: str = "ordered_units",
    ma_window: int = 4,
    ses_alpha: float = 0.3,
    season_length: int = 52,
    horizon: int = 8,
) -> pd.DataFrame:
    """Generate trailing out-of-sample backtest forecasts and forward `horizon`-week forecasts
    for every `(sku_id, market_id)` series in `weekly_df`.
    """
    required_cols = {"sku_id", "market_id", "week", target_col}
    missing = required_cols - set(weekly_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in weekly_df: {sorted(missing)}")

    records: list[dict[str, object]] = []
    grouped = weekly_df.sort_values(["sku_id", "market_id", "week"]).groupby(["sku_id", "market_id"], sort=False)

    for (sku_id, market_id), grp in grouped:
        hist = grp[target_col].to_numpy(dtype=float)
        last_week = int(grp["week"].max())

        ma_pred = moving_average_forecast(hist, window=ma_window, horizon=horizon)
        ses_pred = exponential_smoothing_forecast(hist, alpha=ses_alpha, horizon=horizon)
        sn_pred = seasonal_naive_forecast(hist, season_length=season_length, horizon=horizon)

        # Demand volatility (std) and average over recent 12 weeks for buffer sizing
        recent_slice = hist[-min(12, len(hist)) :]
        demand_mean_12w = float(np.mean(recent_slice))
        demand_std_12w = float(np.std(recent_slice, ddof=1)) if len(recent_slice) > 1 else 0.0

        for h_idx in range(horizon):
            records.append(
                {
                    "sku_id": sku_id,
                    "market_id": market_id,
                    "origin_week": last_week,
                    "forecast_week": last_week + h_idx + 1,
                    "horizon_step": h_idx + 1,
                    "fcst_moving_avg": round(float(ma_pred[h_idx]), 2),
                    "fcst_exp_smoothing": round(float(ses_pred[h_idx]), 2),
                    "fcst_seasonal_naive": round(float(sn_pred[h_idx]), 2),
                    "demand_mean_12w": round(demand_mean_12w, 2),
                    "demand_std_12w": round(demand_std_12w, 2),
                }
            )

    return pd.DataFrame(records)


def evaluate_forecast_accuracy(
    df: pd.DataFrame,
    actual_col: str = "actual",
    forecast_col: str = "forecast",
    group_cols: list[str] | None = None,
) -> pd.DataFrame | dict[str, float]:
    """Compute WMAPE and forecast bias overall or across `group_cols` (e.g., ['sku_id', 'market_id'])."""
    if not group_cols:
        return {
            "wmape": wmape(df[actual_col], df[forecast_col]),
            "forecast_bias": forecast_bias(df[actual_col], df[forecast_col]),
        }

    rows: list[dict[str, object]] = []
    for keys, grp in df.groupby(group_cols, as_index=False, sort=False):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        row = {col: val for col, val in zip(group_cols, key_tuple)}
        row["wmape"] = wmape(grp[actual_col], grp[forecast_col])
        row["forecast_bias"] = forecast_bias(grp[actual_col], grp[forecast_col])
        rows.append(row)

    return pd.DataFrame(rows)