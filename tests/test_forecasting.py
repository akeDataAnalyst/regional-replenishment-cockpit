from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.forecasting import (
    evaluate_forecast_accuracy,
    exponential_smoothing_forecast,
    forecast_bias,
    generate_rolling_forecasts,
    moving_average_forecast,
    seasonal_naive_forecast,
    wmape,
)


def test_moving_average_forecast_uses_trailing_window() -> None:
    history = [10, 20, 30, 40, 50, 100]
    fcst = moving_average_forecast(history, window=3, horizon=4)

    # Last 3 values are 40, 50, 100 -> mean = 63.3333...
    assert fcst.shape == (4,)
    assert np.allclose(fcst, 190.0 / 3.0)


def test_exponential_smoothing_forecast_matches_recursive_level() -> None:
    history = [100.0, 120.0, 80.0, 110.0]
    alpha = 0.4
    fcst = exponential_smoothing_forecast(history, alpha=alpha, horizon=3)

    # Manual check:
    # l0 = 100
    # l1 = 0.4*120 + 0.6*100 = 108
    # l2 = 0.4*80  + 0.6*108 = 96.8
    # l3 = 0.4*110 + 0.6*96.8 = 102.08
    assert fcst.shape == (3,)
    assert np.allclose(fcst, 102.08)


def test_seasonal_naive_forecast_repeats_prior_season() -> None:
    # 10 weeks where week 5 (index 4) = 250, week 6 (index 5) = 300
    history = np.arange(1, 11, dtype=float) * 10
    history[4] = 250.0
    history[5] = 300.0

    fcst = seasonal_naive_forecast(history, season_length=5, horizon=3)
    # horizon step 0 -> index 5 (300.0), step 1 -> index 6 (70.0), step 2 -> index 7 (80.0)
    assert np.allclose(fcst, [300.0, 70.0, 80.0])


def test_wmape_and_forecast_bias_exact_values() -> None:
    actual = [100.0, 200.0, 100.0]       # total actual = 400
    over_fcst = [120.0, 220.0, 110.0]  # total forecast = 450, abs diff = 20 + 20 + 10 = 50
    under_fcst = [80.0, 180.0, 90.0]   # total forecast = 350, abs diff = 20 + 20 + 10 = 50

    assert np.isclose(wmape(actual, over_fcst), 50.0 / 400.0)
    assert np.isclose(forecast_bias(actual, over_fcst), 50.0 / 400.0)
    assert np.isclose(forecast_bias(actual, under_fcst), -50.0 / 400.0)


def test_wmape_and_bias_zero_actual_returns_zero() -> None:
    assert wmape([0.0, 0.0], [10.0, 5.0]) == 0.0
    assert forecast_bias([0.0, 0.0], [10.0, 5.0]) == 0.0


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        moving_average_forecast([10, 20], window=0)
    with pytest.raises(ValueError):
        exponential_smoothing_forecast([10, 20], alpha=1.5)
    with pytest.raises(ValueError):
        seasonal_naive_forecast([], season_length=4)
    with pytest.raises(ValueError):
        wmape([10, 20], [10])


def test_generate_rolling_forecasts_and_grouped_evaluation() -> None:
    df = pd.DataFrame(
        {
            "sku_id": ["NYX-0001"] * 4 + ["NYX-0002"] * 4,
            "market_id": ["DXB_UAE"] * 8,
            "week": [1, 2, 3, 4] * 2,
            "ordered_units": [50, 60, 70, 80, 20, 20, 20, 20],
        }
    )

    out = generate_rolling_forecasts(df, target_col="ordered_units", ma_window=2, ses_alpha=0.5, season_length=2, horizon=2)
    assert len(out) == 4  # 2 series x 2 horizon steps
    assert set(["fcst_moving_avg", "fcst_exp_smoothing", "fcst_seasonal_naive"]).issubset(out.columns)

    eval_df = pd.DataFrame(
        {
            "sku_id": ["NYX-0001", "NYX-0001", "NYX-0002", "NYX-0002"],
            "market_id": ["DXB_UAE"] * 4,
            "actual": [100.0, 100.0, 50.0, 50.0],
            "forecast": [110.0, 110.0, 40.0, 40.0],
        }
    )
    grouped_res = evaluate_forecast_accuracy(eval_df, actual_col="actual", forecast_col="forecast", group_cols=["sku_id"])
    assert len(grouped_res) == 2
    assert np.isclose(grouped_res.loc[grouped_res["sku_id"] == "NYX-0001", "forecast_bias"].iloc[0], 0.10)
    assert np.isclose(grouped_res.loc[grouped_res["sku_id"] == "NYX-0002", "forecast_bias"].iloc[0], -0.20)