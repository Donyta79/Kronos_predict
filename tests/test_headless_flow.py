"""
Integration & End-to-End Headless API Tests for:
  - POST /api/calibrate/check
  - POST /api/calibrate/run (headless sync execution)
  - POST /api/forecast/signal (with metadata tracking & auto-calibration)
"""

import os
import sys
import json
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from webui.app import app
from webui.calibration import (
    save_calibration_profile,
    get_metadata_profile_filename,
    check_profile_status
)


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


def test_calibrate_check_not_found(client):
    """Profile not found should return exists: false and friendly message."""
    resp = client.post('/api/calibrate/check', json={
        'symbol': 'XYZUNKNOWN',
        'timeframe': 'M1',
        'lookback': 1024,
        'horizon': 10,
        'step_size': 20,
        'max_windows': 50
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['exists'] is False
    assert data['message'] == "Chưa từng calibration"
    assert data['symbol'] == "XYZUNKNOWN"
    assert data['timeframe'] == "M1"


def test_calibrate_check_found_and_outdated(client):
    """Profile created >= 2 days ago should report exists: true, is_outdated: true."""
    symbol = "TESTSYM1"
    timeframe = "H1"
    lookback = 1024
    horizon = 10
    step_size = 20
    max_windows = 50

    # Create dummy profile calibrated 3 days ago
    three_days_ago = (datetime.now() - timedelta(days=3)).strftime('%Y-%m-%dT%H:%M:%S')
    dummy_profile = {
        "calibrated_at": three_days_ago,
        "metrics": {
            "directional_accuracy": 0.55,
            "systematic_bias_pct": -0.42,
            "slope_gain_k": 0.85,
            "mae": 15.2,
            "rmse": 22.1,
            "mape": 0.35
        },
        "calibration_factors": {
            "systematic_bias_pct": -0.42,
            "slope_gain_k": 0.85
        }
    }
    saved_path = save_calibration_profile(
        profile=dummy_profile,
        symbol=symbol,
        timeframe=timeframe,
        lookback=lookback,
        horizon=horizon,
        step_size=step_size,
        max_windows=max_windows
    )
    assert os.path.isfile(saved_path)

    try:
        resp = client.post('/api/calibrate/check', json={
            'symbol': symbol,
            'timeframe': timeframe,
            'lookback': lookback,
            'horizon': horizon,
            'step_size': step_size,
            'max_windows': max_windows
        })
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['exists'] is True
        assert data['is_outdated'] is True
        assert data['days_ago'] >= 2.9
        assert data['metrics']['directional_accuracy'] == 0.55
        assert data['metrics']['systematic_bias_pct'] == -0.42
        assert data['metrics']['slope_gain_k'] == 0.85
    finally:
        if os.path.isfile(saved_path):
            os.remove(saved_path)


def test_calibrate_check_recent_valid(client):
    """Profile created recently (< 2 days) should report exists: true, is_outdated: false."""
    symbol = "TESTSYM2"
    timeframe = "H4"
    lookback = 512
    horizon = 10
    step_size = 20
    max_windows = 30

    now_str = datetime.now().strftime('%Y-%m-%dT%H:%M:%S')
    dummy_profile = {
        "calibrated_at": now_str,
        "metrics": {
            "directional_accuracy": 0.70,
            "systematic_bias_pct": 0.15,
            "slope_gain_k": 1.25,
            "mae": 12.0,
            "rmse": 18.0,
            "mape": 0.28
        },
        "calibration_factors": {
            "systematic_bias_pct": 0.15,
            "slope_gain_k": 1.25
        }
    }
    saved_path = save_calibration_profile(
        profile=dummy_profile,
        symbol=symbol,
        timeframe=timeframe,
        lookback=lookback,
        horizon=horizon,
        step_size=step_size,
        max_windows=max_windows
    )

    try:
        resp = client.post('/api/calibrate/check', json={
            'symbol': symbol,
            'timeframe': timeframe,
            'lookback': lookback,
            'horizon': horizon,
            'step_size': step_size,
            'max_windows': max_windows
        })
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['exists'] is True
        assert data['is_outdated'] is False
        assert data['days_ago'] < 1.0
        assert data['metrics']['directional_accuracy'] == 0.70
    finally:
        if os.path.isfile(saved_path):
            os.remove(saved_path)


def test_calibrate_run_headless_sync(client, tmp_path, monkeypatch):
    """Headless automated calibration with sync=True returning completed profile immediately."""
    import webui.app as app_module

    # Mock timesfm inference predictor in execute_calibration
    class DummyTFM:
        def forecast(self, inputs, freq=None):
            results = []
            for inp in inputs:
                last = inp[-1]
                h_len = 128
                preds = [last * (1.0 + 0.001 * (i + 1)) for i in range(h_len)]
                results.append(preds)
            return np.array(results), None

    monkeypatch.setattr(app_module, 'tfm', DummyTFM())

    # Create small test CSV dataset
    n_candles = 150
    closes = 2000.0 + np.cumsum(np.random.normal(0.5, 2.0, n_candles))
    test_csv = tmp_path / "TESTSYNC_H1_150.csv"
    df = pd.DataFrame({
        'time': pd.date_range('2026-01-01', periods=n_candles, freq='1h').strftime('%Y-%m-%d %H:%M:%S'),
        'open': closes - 1.0,
        'high': closes + 2.0,
        'low': closes - 2.0,
        'close': closes,
        'volume': 100
    })
    df.to_csv(test_csv, index=False)

    resp = client.post('/api/calibrate/run', json={
        'symbol': 'TESTSYNC',
        'timeframe': 'H1',
        'lookback': 80,
        'horizon': 10,
        'step_size': 10,
        'max_windows': 3,
        'file_path': str(test_csv),
        'sync': True
    })

    assert resp.status_code == 200
    data = resp.get_json()
    assert data['success'] is True
    assert 'file_path' in data
    assert os.path.isfile(data['file_path'])
    profile = data['profile']
    assert 'metrics' in profile
    assert 'directional_accuracy' in profile['metrics']
    assert 'systematic_bias_pct' in profile['metrics']
    assert 'slope_gain_k' in profile['metrics']

    # Clean up generated profile
    if os.path.isfile(data['file_path']):
        os.remove(data['file_path'])


def test_forecast_signal_with_and_without_calibration(client, monkeypatch):
    """POST /api/forecast/signal with use_calibration: true vs false."""
    import webui.app as app_module

    # Mock timesfm inference
    class DummyTFM:
        def forecast(self, inputs, freq=None):
            inp = inputs[0]
            last = inp[-1]
            h_len = 10
            preds = [last * (1.0 + 0.002 * (i + 1)) for i in range(h_len)]
            return np.array([preds]), None

    monkeypatch.setattr(app_module, 'tfm', DummyTFM())

    # 1. Test with use_calibration = False
    resp = client.post('/api/forecast/signal', json={
        'symbol': 'XAUUSD',
        'timeframe': 'H1',
        'lookback': 64,
        'horizon': 10,
        'use_calibration': False
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['status'] == 'success'
    assert data['calibration']['applied'] is False
    assert data['calibration']['message'] == 'Disabled'
    assert 'action' in data
    assert 'metrics' in data
    assert 'execution_levels' in data

    # 2. Test with use_calibration = True on calibrated asset
    # Create calibration profile for XAUUSD H1
    now_str = datetime.now().strftime('%Y-%m-%dT%H:%M:%S')
    cal_prof = {
        "calibrated_at": now_str,
        "metrics": {
            "directional_accuracy": 0.65,
            "systematic_bias_pct": -0.25,
            "slope_gain_k": 0.90,
            "mae": 10.0,
            "rmse": 14.0,
            "mape": 0.20
        },
        "calibration_factors": {
            "systematic_bias_pct": -0.25,
            "slope_gain_k": 0.90
        }
    }
    saved_path = save_calibration_profile(
        profile=cal_prof,
        symbol="XAUUSD",
        timeframe="H1",
        lookback=64,
        horizon=10,
        step_size=20,
        max_windows=50
    )

    try:
        resp = client.post('/api/forecast/signal', json={
            'symbol': 'XAUUSD',
            'timeframe': 'H1',
            'lookback': 64,
            'horizon': 10,
            'use_calibration': True
        })
        assert resp.status_code == 200
        sig_data = resp.get_json()
        assert sig_data['status'] == 'success'
        cal_meta = sig_data['calibration']
        assert cal_meta['applied'] is True
        assert cal_meta['systematic_bias_pct'] == -0.25
        assert cal_meta['slope_gain_k'] == 0.90
        assert cal_meta['directional_accuracy'] == 0.65
        assert cal_meta['is_outdated'] is False
        assert 'raw_terminal_price' in cal_meta
        assert 'calibrated_terminal_price' in cal_meta
        assert 'profile_file' in cal_meta
    finally:
        if os.path.isfile(saved_path):
            os.remove(saved_path)


def test_calibrate_run_insufficient_candles_returns_400(client, tmp_path):
    """If total candles < lookback + horizon, returns HTTP 400 with descriptive error."""
    n_candles = 50
    closes = 2000.0 + np.cumsum(np.random.normal(0.1, 1.0, n_candles))
    test_csv = tmp_path / "SHORT_H1_50.csv"
    df = pd.DataFrame({
        'time': pd.date_range('2026-01-01', periods=n_candles, freq='1h').strftime('%Y-%m-%d %H:%M:%S'),
        'open': closes,
        'high': closes + 1.0,
        'low': closes - 1.0,
        'close': closes,
        'tick_volume': 100
    })
    df.to_csv(test_csv, index=False)

    resp = client.post('/api/calibrate/run', json={
        'symbol': 'SHORT',
        'timeframe': 'H1',
        'lookback': 80,
        'horizon': 10,
        'file_path': str(test_csv)
    })
    assert resp.status_code == 400
    data = resp.get_json()
    assert data['status'] == 'error'
    assert 'không đủ mức tối thiểu' in data['message']


def test_calibrate_run_adaptive_windows(client, tmp_path, monkeypatch):
    """If total candles < needed_candles, auto adjusts actual_windows without exploding."""
    import webui.app as app_module

    class DummyTFM:
        def forecast(self, inputs, freq=None):
            results = []
            for inp in inputs:
                last = inp[-1]
                h_len = 128
                preds = [last * (1.0 + 0.001 * (i + 1)) for i in range(h_len)]
                results.append(preds)
            return np.array(results), None

    monkeypatch.setattr(app_module, 'tfm', DummyTFM())

    # Total 120 candles, lookback=80, horizon=10, step=10
    # Needed for 10 windows: 80 + 100 + 10 = 190 > 120.
    # actual_windows = (120 - 80 - 10) // 10 = 3 windows!
    n_candles = 120
    closes = 2000.0 + np.cumsum(np.random.normal(0.1, 1.0, n_candles))
    test_csv = tmp_path / "ADAPTIVE_H1_120.csv"
    df = pd.DataFrame({
        'time': pd.date_range('2026-01-01', periods=n_candles, freq='1h').strftime('%Y-%m-%d %H:%M:%S'),
        'open': closes,
        'high': closes + 1.0,
        'low': closes - 1.0,
        'close': closes,
        'tick_volume': 100
    })
    df.to_csv(test_csv, index=False)

    resp = client.post('/api/calibrate/run', json={
        'symbol': 'ADAPTIVE',
        'timeframe': 'H1',
        'lookback': 80,
        'horizon': 10,
        'step_size': 10,
        'max_windows': 10,
        'file_path': str(test_csv)
    })

    assert resp.status_code == 200
    data = resp.get_json()
    assert data['success'] is True
    assert data['actual_windows'] == 3
    assert os.path.isfile(data['file_path'])
    if os.path.isfile(data['file_path']):
        os.remove(data['file_path'])


def test_calibrate_run_requested_scenarios(client, monkeypatch):
    """
    Test the exact 2 scenarios requested:
    1. BTCUSD H4 with lookback=1024, horizon=15, step_size=20, max_windows=50
    2. XAUUSD m15 with lookback=1024, horizon=15, step_size=20, max_windows=50
    """
    import webui.app as app_module

    class DummyTFM:
        def forecast(self, inputs, freq=None):
            results = []
            for inp in inputs:
                last = inp[-1]
                h_len = 128
                preds = [last * (1.0 + 0.001 * (i + 1)) for i in range(h_len)]
                results.append(preds)
            return np.array(results), None

    monkeypatch.setattr(app_module, 'tfm', DummyTFM())

    # Scenario 1: BTCUSD H4
    resp1 = client.post('/api/calibrate/run', json={
        "symbol": "BTCUSD",
        "timeframe": "H4",
        "lookback": 1024,
        "horizon": 15,
        "step_size": 20,
        "max_windows": 50
    })
    assert resp1.status_code == 200
    data1 = resp1.get_json()
    assert data1['success'] is True or data1['status'] == 'success'
    assert 'file_path' in data1
    assert os.path.isfile(data1['file_path'])
    assert "BTCUSD" in data1['file_path'].upper()
    assert "H4" in data1['file_path'].upper()

    # Scenario 2: XAUUSD m15 (lowercase timeframe)
    resp2 = client.post('/api/calibrate/run', json={
        "symbol": "XAUUSD",
        "timeframe": "m15",
        "lookback": 1024,
        "horizon": 15,
        "step_size": 20,
        "max_windows": 50
    })
    assert resp2.status_code == 200
    data2 = resp2.get_json()
    assert data2['success'] is True or data2['status'] == 'success'
    assert 'file_path' in data2
    assert os.path.isfile(data2['file_path'])
    assert "XAUUSD" in data2['file_path'].upper()
    assert "M15" in data2['file_path'].upper()


