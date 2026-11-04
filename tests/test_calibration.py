"""
Unit tests for WalkForwardCalibrator and Auto-Calibration Engine
"""

import os
import sys
import shutil
import tempfile
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from webui.calibration import (
    WalkForwardCalibrator,
    apply_calibration,
    save_calibration_profile,
    load_calibration_profile
)


def test_walk_forward_calibrator_synthetic():
    # Generate 500 synthetic candles with an upward trend
    np.random.seed(42)
    n = 300
    base = 2000.0
    drift = np.linspace(0, 50, n)
    noise = np.random.normal(0, 2, n)
    closes = base + drift + noise

    df = pd.DataFrame({
        'time': pd.date_range('2024-01-01', periods=n, freq='1h'),
        'open': closes - 0.5,
        'high': closes + 1.0,
        'low': closes - 1.0,
        'close': closes,
        'volume': 100
    })

    lookback = 100
    horizon = 10
    step = 20

    calibrator = WalkForwardCalibrator(
        df=df,
        lookback_len=lookback,
        horizon_len=horizon,
        step_size=step,
        max_windows=5
    )

    indices = calibrator.get_window_indices()
    assert len(indices) == 5
    assert indices[-1] + horizon <= n

    # Mock predictor that predicts a slight upward drift
    def mock_predictor(hist, h):
        last_val = hist[-1]
        # Predicts +1 pt per step
        return np.array([last_val + (i + 1) * 1.0 for i in range(h)])

    callback_records = []
    def progress_cb(cur, total, pct, eta, msg):
        callback_records.append((cur, total, pct))

    profile = calibrator.run(mock_predictor, progress_callback=progress_cb)

    assert len(callback_records) == 5
    assert profile['total_windows_tested'] == 5
    assert 'metrics' in profile
    assert 'mae' in profile['metrics']
    assert 'rmse' in profile['metrics']
    assert 'directional_accuracy_pct' in profile['metrics']
    assert 'calibration_factors' in profile
    assert 'slope_gain_k' in profile['calibration_factors']
    assert 'systematic_bias_pct' in profile['calibration_factors']
    assert 'quantile_p05_ratio' in profile['calibration_factors']
    assert 'quantile_p95_ratio' in profile['calibration_factors']
    
    # Assert k is within safe bounds
    k = profile['calibration_factors']['slope_gain_k']
    assert 0.1 <= k <= 3.5


def test_zero_division_flat_prices():
    # Test completely flat line to ensure zero division safety
    n = 150
    df = pd.DataFrame({
        'close': [100.0] * n
    })

    calibrator = WalkForwardCalibrator(
        df=df,
        lookback_len=50,
        horizon_len=10,
        step_size=10
    )

    def flat_predictor(hist, h):
        return np.array([100.0] * h)

    profile = calibrator.run(flat_predictor)
    assert profile['metrics']['mae'] == 0.0
    assert profile['calibration_factors']['systematic_bias_pct'] == 0.0
    assert profile['calibration_factors']['slope_gain_k'] == 1.0


def test_apply_calibration_formula():
    # Baseline price: 2000.0
    base_p = 2000.0
    # Raw predictions: 2005.0, 2010.0, 2015.0
    raw = [2005.0, 2010.0, 2015.0]

    # Test 1: Identity profile (bias = 0, k = 1)
    profile_id = {
        'calibration_factors': {
            'systematic_bias_ratio': 0.0,
            'slope_gain_k': 1.0,
            'quantile_p05_ratio': -0.01,
            'quantile_p95_ratio': 0.01
        }
    }
    res_id = apply_calibration(raw, base_p, profile_id)
    np.testing.assert_allclose(res_id['calibrated'], raw)

    # Test 2: Bias positive (+0.1% overshoot -> should subtract 0.001 * 2000 = 2.0 pts)
    profile_bias = {
        'calibration_factors': {
            'systematic_bias_ratio': 0.001,
            'slope_gain_k': 1.0,
            'quantile_p05_ratio': -0.01,
            'quantile_p95_ratio': 0.01
        }
    }
    res_bias = apply_calibration(raw, base_p, profile_bias)
    expected_cal = [2003.0, 2008.0, 2013.0]
    np.testing.assert_allclose(res_bias['calibrated'], expected_cal)
    assert res_bias['bias_applied_pts'] == 2.0

    # Test 3: Gain k = 1.5 (scale delta from base_p by 1.5)
    # raw - base = [5, 10, 15] -> delta * 1.5 = [7.5, 15.0, 22.5] -> base + delta*1.5 = [2007.5, 2015.0, 2022.5]
    profile_gain = {
        'calibration_factors': {
            'systematic_bias_ratio': 0.0,
            'slope_gain_k': 1.5,
            'quantile_p05_ratio': -0.01,
            'quantile_p95_ratio': 0.01
        }
    }
    res_gain = apply_calibration(raw, base_p, profile_gain)
    expected_gain = [2007.5, 2015.0, 2022.5]
    np.testing.assert_allclose(res_gain['calibrated'], expected_gain)

    # Test 4: Quantile bounds
    assert len(res_gain['upper_bound']) == len(raw)
    assert len(res_gain['lower_bound']) == len(raw)
    # Upper bound should be >= Lower bound
    for u, l in zip(res_gain['upper_bound'], res_gain['lower_bound']):
        assert u >= l


def test_save_and_load_profile():
    tmp_dir = tempfile.mkdtemp()
    try:
        profile = {
            'metrics': {'mae': 5.2, 'directional_accuracy_pct': 72.5},
            'calibration_factors': {
                'systematic_bias_ratio': 0.0005,
                'slope_gain_k': 1.2
            }
        }
        saved_path = save_calibration_profile(profile, "BTCUSD", "H1", base_dir=tmp_dir)
        assert os.path.exists(saved_path)

        loaded = load_calibration_profile("BTCUSD", "H1", search_dirs=[tmp_dir])
        assert loaded is not None
        assert loaded['symbol'] == 'BTCUSD'
        assert loaded['timeframe'] == 'H1'
        assert loaded['calibration_factors']['slope_gain_k'] == 1.2
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    pytest.main(['-v', __file__])
