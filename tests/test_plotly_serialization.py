"""
Test Suite for Plotly Serialization and Traces in Kronos WebUI
"""

import os
import sys
import json
import pytest

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from webui.app import app, load_data_file, MODEL_AVAILABLE


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


def test_plotly_chart_serialization(client):
    """Verify prediction chart produces clean standard JSON lists (no bdata/base64 dicts)"""
    # 1. Load model
    load_res = client.post('/api/load-model', json={'model_key': 'kronos-small', 'device': 'cpu'})
    assert load_res.status_code == 200, f"Model load failed: {load_res.get_json()}"

    # 2. Find a test data file
    csv_file = 'data/XAUUSD_H1_520.csv'
    if not os.path.exists(csv_file):
        # Fetch or fallback
        pytest.skip(f"{csv_file} does not exist")

    # 3. Call predict
    pred_res = client.post('/api/predict', json={
        'file_path': csv_file,
        'mode': 'backtest',
        'use_calibration': False,
        'lookback': 400,
        'pred_len': 120,
        'temperature': 1.0,
        'top_p': 0.9,
        'sample_count': 1
    })

    assert pred_res.status_code == 200
    res_data = pred_res.get_json()
    assert res_data.get('success') is True
    assert 'chart' in res_data

    chart = json.loads(res_data['chart'])
    assert 'data' in chart
    assert 'layout' in chart

    traces = chart['data']
    assert len(traces) == 3, f"Expected 3 traces, got {len(traces)}"

    # Trace 1: Historical Candlestick
    t1 = traces[0]
    assert t1['type'] == 'candlestick'
    assert 'Lịch sử' in t1['name']
    assert isinstance(t1['x'], list), "Trace 1 x must be a list of strings, not a dict/bdata"
    assert isinstance(t1['open'], list), "Trace 1 open must be a list of floats, not a dict/bdata"
    assert isinstance(t1['high'], list), "Trace 1 high must be a list of floats, not a dict/bdata"
    assert isinstance(t1['low'], list), "Trace 1 low must be a list of floats, not a dict/bdata"
    assert isinstance(t1['close'], list), "Trace 1 close must be a list of floats, not a dict/bdata"
    assert len(t1['x']) == 400
    assert isinstance(t1['x'][0], str)
    assert isinstance(t1['open'][0], (int, float))

    # Trace 2: Actual comparison line (blue dashed)
    t2 = traces[1]
    assert t2['type'] == 'scatter'
    assert t2['mode'] == 'lines'
    assert 'Thực tế' in t2['name']
    assert t2['line']['dash'] == 'dash'
    assert t2['line']['color'] == '#2563eb'
    assert isinstance(t2['x'], list)
    assert isinstance(t2['y'], list)
    assert len(t2['x']) == 121  # 1 connected point + 120 actual points
    assert isinstance(t2['y'][0], (int, float))

    # Trace 3: Prediction line (orange/red solid)
    t3 = traces[2]
    assert t3['type'] == 'scatter'
    assert t3['mode'] == 'lines'
    assert 'Dự báo' in t3['name']
    assert t3['line']['color'] == '#ea580c'
    assert isinstance(t3['x'], list)
    assert isinstance(t3['y'], list)
    assert len(t3['x']) == 121  # 1 connected point + 120 pred points
    assert isinstance(t3['y'][0], (int, float))

    # Check layout
    layout = chart['layout']
    assert layout['xaxis']['type'] == 'date'
    assert layout['xaxis']['autorange'] in (True, False)
    assert layout['yaxis']['autorange'] is True
    assert layout['yaxis']['fixedrange'] is False

    print("\n[PASS] Verified Plotly prediction chart: 3 clean traces generated without bdata/serialization bugs.")


if __name__ == '__main__':
    pytest.main(['-v', __file__])

