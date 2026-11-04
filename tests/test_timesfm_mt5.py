"""
E2E Integration Test: Google TimesFM 2.0 (500M) on MT5 Financial Data Pipeline
"""

import os
import sys
import json
import pytest
import numpy as np
import pandas as pd

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from webui.app import app, tfm, TIMESFM_AVAILABLE, MT5SessionManager, mt5


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


def test_timesfm2_500m_model_loading_and_inference():
    """Verify TimesFM 2.0 (500M) initialization, checkpoint loading, and CPU inference with 1024 context."""
    import timesfm
    
    print("\n--- 1. Testing TimesFM 2.0 (500M) Model Loading on CPU ---")
    model = timesfm.TimesFm(
        context_len=1024,
        horizon_len=128,
        input_patch_len=32,
        output_patch_len=128,
        num_layers=50,
        model_dims=1280,
        backend="cpu",
        use_positional_embedding=False,
    )
    model.load_from_checkpoint(repo_id="google/timesfm-2.0-500m-pytorch")
    assert model is not None, "Failed to instantiate TimesFm"

    print("--- 2. Testing Direct Forecast with 1024 Context Length (10 Future Candles) ---")
    np.random.seed(42)
    sample_close = np.cumprod(1 + np.random.normal(0, 0.002, 1024)) * 2650.0
    sample_close = sample_close.astype(np.float32)

    inputs = [sample_close]
    point_forecast, _ = model.forecast(inputs, freq=[0])

    assert point_forecast.shape == (1, 128), f"Expected shape (1, 128), got {point_forecast.shape}"
    forecast_10 = point_forecast[0][:10]
    assert len(forecast_10) == 10
    assert not np.isnan(forecast_10).any(), "Forecast contains NaN values"
    assert not np.isinf(forecast_10).any(), "Forecast contains Inf values"

    print(f"[OK] Point forecast shape: {point_forecast.shape}")
    print(f"[OK] 10 predicted future closes: {[round(float(v), 2) for v in forecast_10]}")


def test_e2e_xauusd_h4_timesfm2_prediction(client):
    """Test full pipeline: Fetch MT5 XAUUSD H4 candles -> TimesFM 2.0 Prediction API -> Plotly Chart."""
    print("\n--- 3. Testing MT5 XAUUSD H4 Fetch / Fallback ---")
    csv_file = 'data/XAUUSD_H4_latest.csv'
    
    # Try fetching fresh candles from MT5 if connected
    res = client.post('/api/mt5/fetch_candles', json={
        'symbol': 'XAUUSD',
        'timeframe': 'H4',
        'count': 1024
    })
    if res.status_code == 200 and res.get_json().get('success'):
        csv_file = res.get_json()['file_path']
        print(f"[OK] Fresh MT5 data synced to: {csv_file}")
    elif not os.path.exists(csv_file):
        csv_file = 'data/XAUUSD_H1_latest.csv'
        if not os.path.exists(csv_file):
            csv_file = 'data/BTCUSD_M15_latest.csv'
    
    print(f"[INFO] Using test data file: {csv_file}")
    assert os.path.exists(csv_file), f"No test data file available at {csv_file}"

    # Verify model loading via API
    load_res = client.post('/api/load-model', json={'model_key': 'timesfm-2.0-500m-pytorch'})
    assert load_res.status_code == 200, f"Model load failed: {load_res.get_json()}"

    print("--- 4. Calling /api/predict with lookback=1024 (or max available), predict_length=10 ---")
    df = pd.read_csv(csv_file)
    avail_len = len(df)
    test_lookback = min(1024, avail_len - 15) if avail_len > 60 else min(512, avail_len)

    predict_res = client.post('/api/predict', json={
        'file_path': csv_file,
        'lookback': test_lookback,
        'predict_length': 10,
        'pred_len': 10
    })

    assert predict_res.status_code == 200, f"Predict failed: {predict_res.get_json()}"
    data = predict_res.get_json()

    assert data.get('status') == 'success' or data.get('success') is True
    assert 'history_times' in data
    assert 'history_closes' in data
    assert 'predicted_times' in data
    assert 'predicted_closes' in data

    predicted_closes = data['predicted_closes']
    predicted_times = data['predicted_times']

    assert len(predicted_closes) == 10, f"Expected 10 predicted points, got {len(predicted_closes)}"
    assert len(predicted_times) == 10, f"Expected 10 predicted times, got {len(predicted_times)}"

    for v in predicted_closes:
        assert isinstance(v, (int, float))
        assert not np.isnan(v)
        assert not np.isinf(v)

    print(f"[OK] TimesFM 2.0 prediction successfully returned {len(predicted_closes)} points.")
    print(f"[OK] Predicted closes (10 candles): {[round(p, 2) for p in predicted_closes]}")

    # Check chart structure
    assert 'chart' in data
    chart = json.loads(data['chart'])
    assert 'data' in chart
    traces = chart['data']
    assert len(traces) >= 2, f"Expected at least 2 traces, got {len(traces)}"

    # Verify no raw binary serialization (bdata)
    for trace in traces:
        for key in ('x', 'y', 'open', 'high', 'low', 'close'):
            if key in trace:
                val = trace[key]
                assert not (isinstance(val, dict) and 'bdata' in val), f"Found binary bdata in trace {trace.get('name')}"

    print("[OK] Plotly chart serialization validated with TimesFM 2.0.")


def test_forecast_signal_endpoint(client):
    """Test quantitative signal endpoint /api/forecast/signal for external TradingAgents."""
    print("\n--- 5. Testing Quantitative Signal API: /api/forecast/signal ---")
    res = client.post('/api/forecast/signal', json={
        'symbol': 'XAUUSD',
        'timeframe': 'H1',
        'lookback': 512,
        'horizon': 10
    })

    assert res.status_code == 200, f"Signal API error: {res.get_json()}"
    data = res.get_json()

    assert data.get('status') == 'success'
    assert data.get('symbol') == 'XAUUSD'
    assert data.get('timeframe') == 'H1'
    assert 'current_price' in data and data['current_price'] > 0
    assert data.get('action') in ['STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL']
    assert data.get('confidence') in ['HIGH', 'MEDIUM', 'LOW']
    assert len(data.get('projected_closes', [])) == 10

    # Validate metrics
    metrics = data.get('metrics', {})
    assert 'slope_pct_per_bar' in metrics
    assert 'snr' in metrics
    assert metrics.get('horizon_bars') == 10

    # Validate execution levels
    levels = data.get('execution_levels', {})
    assert 'target_price' in levels
    assert 'suggested_sl' in levels
    assert 'suggested_tp' in levels
    assert 'risk_reward_ratio' in levels and levels['risk_reward_ratio'] > 0

    print(f"[OK] Signal Action: {data['action']} (Confidence: {data['confidence']})")
    print(f"[OK] Current Price: {data['current_price']}, TP: {levels['suggested_tp']}, SL: {levels['suggested_sl']}, RRR: {levels['risk_reward_ratio']}")
    print(f"[OK] Quantitative Metrics: Slope={metrics['slope_pct_per_bar']}%/bar, SNR={metrics['snr']}")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
