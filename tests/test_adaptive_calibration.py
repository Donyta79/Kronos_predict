"""
Test Suite for 3-Tier Adaptive Calibration & Mathematical Safeguards
=====================================================================
Covers:
1. Scenario 1 (Large Dataset >2000 bars): Runs default standard parameters.
2. Scenario 2 (Medium Dataset ~300 weekly bars): Auto scales down parameters and achieves ADAPTED_SUCCESS.
3. Scenario 3 (Sparse Dataset ~80 weekly bars): Returns HTTP 200 with INSUFFICIENT_DATA and D1 recommendation.
4. Flat data resilience: Prevents ZeroDivisionError and NaN/Inf when prices are unchanged.
5. Timeout management: Early break with partial_calibration=True when exceeding timeout threshold.
"""

import os
import sys
import time
import pytest
import numpy as np
import pandas as pd

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kronos.services.calibrate_service import (
    determine_adaptive_calibration_plan,
    is_weekly_timeframe,
    AdaptivePlan
)
from webui.calibration import WalkForwardCalibrator, apply_calibration
from webui.app import app


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


def make_synthetic_df(n_bars: int, flat: bool = False, base_price: float = 2000.0) -> pd.DataFrame:
    """Fast in-memory synthetic candlestick DataFrame generator"""
    dates = pd.date_range("2020-01-01", periods=n_bars, freq="1W")
    if flat:
        prices = np.full(n_bars, base_price, dtype=np.float64)
    else:
        np.random.seed(42)
        prices = base_price + np.cumsum(np.random.randn(n_bars) * 2.0)

    return pd.DataFrame({
        "time": dates,
        "open": prices,
        "high": prices + 1.0,
        "low": prices - 1.0,
        "close": prices,
        "tick_volume": 1000
    })


def test_scenario_1_large_dataset_default(tmp_path, client, monkeypatch):
    """Scenario 1: N >= 2000 bars runs standard default parameters."""
    n_bars = 2200
    df = make_synthetic_df(n_bars)
    csv_path = tmp_path / "large_w1.csv"
    df.to_csv(csv_path, index=False)

    # Unit check on planner
    plan = determine_adaptive_calibration_plan(
        symbol="XAUUSD",
        timeframe="W1",
        n_bars=n_bars,
        lookback=1024,
        windows=50,
        step=20,
        horizon=10
    )
    assert plan.scenario == 1
    assert plan.adaptive_mode == "DEFAULT"
    assert plan.lookback == 1024
    assert plan.windows == 50
    assert plan.step == 20
    assert plan.is_executable is True

    # Fast mock for TimesFM
    import webui.app as app_module
    class FastMockTFM:
        def forecast(self, inputs, freq=None):
            return np.array([[inp[-1] * 1.001] * 10 for inp in inputs]), None

    monkeypatch.setattr(app_module, 'tfm', FastMockTFM())

    # Integration API call
    resp = client.post('/api/calibrate/run', json={
        'symbol': 'XAUUSD',
        'timeframe': 'W1',
        'lookback': 1024,
        'horizon': 10,
        'step_size': 20,
        'max_windows': 50,
        'file_path': str(csv_path),
        'sync': True
    })

    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert data["success"] is True
    assert data["adaptive_mode"] == "DEFAULT"
    assert "profile" in data


def test_scenario_2_medium_dataset_adapted(tmp_path, client, monkeypatch):
    """Scenario 2: N = 300 weekly bars auto-scales down to optimal parameters."""
    n_bars = 300
    df = make_synthetic_df(n_bars)
    csv_path = tmp_path / "medium_w1.csv"
    df.to_csv(csv_path, index=False)

    # Unit check on planner
    plan = determine_adaptive_calibration_plan(
        symbol="BTCUSD",
        timeframe="W1",
        n_bars=n_bars,
        lookback=1024,
        windows=50,
        step=20,
        horizon=10
    )
    assert plan.scenario == 2
    assert plan.adaptive_mode == "ADAPTED"
    assert plan.windows <= 15
    assert plan.step >= 5
    assert plan.lookback >= 32
    assert "Tự động tối ưu" in plan.note
    assert plan.is_executable is True

    # Fast mock for TimesFM
    import webui.app as app_module
    class FastMockTFM:
        def forecast(self, inputs, freq=None):
            return np.array([[inp[-1] * 1.002] * 10 for inp in inputs]), None

    monkeypatch.setattr(app_module, 'tfm', FastMockTFM())

    # Integration API call
    resp = client.post('/api/calibrate/run', json={
        'symbol': 'BTCUSD',
        'timeframe': 'W1',
        'lookback': 1024,
        'horizon': 10,
        'step_size': 20,
        'max_windows': 50,
        'file_path': str(csv_path),
        'sync': True
    })

    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ADAPTED_SUCCESS"
    assert data["success"] is True
    assert data["adaptive_mode"] == "ADAPTED"
    assert "note" in data
    assert f"{n_bars} nến" in data["note"]
    assert "profile" in data


def test_scenario_3_sparse_dataset_d1_recommendation(tmp_path, client):
    """Scenario 3: N = 80 weekly bars returns HTTP 200 with D1 recommendation."""
    n_bars = 80
    df = make_synthetic_df(n_bars)
    csv_path = tmp_path / "sparse_w1.csv"
    df.to_csv(csv_path, index=False)

    # Unit check on planner
    plan = determine_adaptive_calibration_plan(
        symbol="AAPL",
        timeframe="W1",
        n_bars=n_bars,
        lookback=1024,
        windows=50,
        step=20,
        horizon=10
    )
    assert plan.scenario == 3
    assert plan.adaptive_mode == "INSUFFICIENT_DATA"
    assert plan.is_executable is False
    assert "chuyển sang khung D1" in plan.recommendation

    # Integration API call: MUST return HTTP 200 (not 400 or 422)
    resp = client.post('/api/calibrate/run', json={
        'symbol': 'AAPL',
        'timeframe': 'W1',
        'lookback': 1024,
        'horizon': 10,
        'step_size': 20,
        'max_windows': 50,
        'file_path': str(csv_path),
        'sync': True
    })

    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "INSUFFICIENT_DATA"
    assert data["actual_bars"] == 80
    assert data["min_required"] == 150
    assert "recommendation" in data
    assert "Dữ liệu khung W1 chỉ có 80 nến" in data["recommendation"]
    assert "chuyển sang khung D1" in data["recommendation"]


def test_flat_data_resilience_no_zero_division():
    """Flat candlestick data must not trigger ZeroDivisionError or NaN/Inf."""
    n_bars = 200
    df = make_synthetic_df(n_bars, flat=True, base_price=2000.0)

    calibrator = WalkForwardCalibrator(
        df=df,
        lookback_len=64,
        horizon_len=10,
        step_size=10,
        max_windows=5
    )

    def flat_predictor(hist, h):
        return np.full(h, hist[-1])

    profile = calibrator.run(predictor_fn=flat_predictor)
    assert profile is not None
    metrics = profile["metrics"]
    assert metrics["slope_gain_k"] == 1.0
    assert metrics["systematic_bias_pct"] == 0.0
    assert not np.isnan(metrics["mae"])
    assert not np.isnan(metrics["rmse"])

    # Test apply_calibration with flat data
    res = apply_calibration([2000.0] * 10, 2000.0, profile)
    assert all(not np.isnan(x) for x in res["calibrated"])
    assert all(not np.isinf(x) for x in res["calibrated"])


def test_timeout_partial_calibration():
    """WalkForwardCalibrator breaks early and flags partial_calibration=True when timeout exceeded."""
    n_bars = 300
    df = make_synthetic_df(n_bars)

    calibrator = WalkForwardCalibrator(
        df=df,
        lookback_len=64,
        horizon_len=10,
        step_size=5,
        max_windows=20
    )

    def slow_predictor(hist, h):
        time.sleep(0.02)  # 20ms per prediction
        return np.full(h, hist[-1])

    # Run with very short timeout of 0.05 seconds
    profile = calibrator.run(
        predictor_fn=slow_predictor,
        timeout_seconds=0.05
    )

    assert profile is not None
    assert profile["partial_calibration"] is True
    assert profile["total_windows_tested"] < profile["total_windows_planned"]
    assert profile["total_windows_tested"] > 0
    assert not np.isnan(profile["metrics"]["mae"])


def test_nan_inf_model_output_sanitization():
    """Outputs with NaN/Inf values are properly sanitized without crashing."""
    n_bars = 200
    df = make_synthetic_df(n_bars)

    calibrator = WalkForwardCalibrator(
        df=df,
        lookback_len=64,
        horizon_len=10,
        step_size=10,
        max_windows=5
    )

    def nan_inf_predictor(hist, h):
        # Deliberately return NaN and Inf
        pred = np.full(h, hist[-1])
        pred[0] = float("nan")
        pred[1] = float("inf")
        return pred

    profile = calibrator.run(predictor_fn=nan_inf_predictor)
    assert profile is not None
    metrics = profile["metrics"]
    assert not np.isnan(metrics["slope_gain_k"])
    assert not np.isnan(metrics["systematic_bias_pct"])

