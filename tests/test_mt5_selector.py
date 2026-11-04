"""
Test Suite for MT5 Symbol Explorer & Candle Fetcher in Kronos WebUI
"""

import os
import sys
import pytest

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from webui.app import app, MT5_AVAILABLE, mt5


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


def test_mt5_symbols_endpoint(client):
    """Verify GET /api/mt5/symbols returns classified asset groups"""
    if not MT5_AVAILABLE:
        pytest.skip("MetaTrader5 library is not available in environment")

    response = client.get('/api/mt5/symbols')
    assert response.status_code == 200
    data = response.get_json()

    assert data.get('success') is True
    groups = data.get('groups', {})
    assert 'Metals' in groups
    assert 'Forex' in groups

    metals = groups['Metals']
    assert len(metals) > 0

    # Verify XAUUSD exists in Metals
    xau = next((s for s in metals if 'XAUUSD' in s['name']), None)
    assert xau is not None, "XAUUSD should be present in Metals group"
    assert 'name' in xau
    assert 'digits' in xau
    assert 'spread' in xau
    print(f"\n[PASS] Verified MT5 symbols: found {len(groups)} categories, XAUUSD found in Metals.")


def test_mt5_fetch_candles_endpoint(client):
    """Verify POST /api/mt5/fetch_candles fetches live data and saves CSV backup"""
    if not MT5_AVAILABLE:
        pytest.skip("MetaTrader5 library is not available in environment")

    payload = {
        'symbol': 'XAUUSD',
        'timeframe': 'H1',
        'count': 520
    }
    response = client.post('/api/mt5/fetch_candles', json=payload)
    assert response.status_code == 200
    data = response.get_json()

    assert data.get('success') is True
    assert data.get('count') == 520
    assert data.get('latest_close') > 0
    assert 'data_info' in data
    assert data['data_info']['rows'] == 520

    csv_path = data.get('file_path')
    assert csv_path is not None
    assert os.path.exists(csv_path), f"CSV backup file not found at {csv_path}"
    print(f"\n[PASS] Verified MT5 candles: fetched 520 bars for XAUUSD (H1), close={data['latest_close']}, file={csv_path}")


def test_mt5_session_preservation(client):
    """Verify mt5.shutdown() was NOT invoked and terminal session remains active"""
    if not MT5_AVAILABLE:
        pytest.skip("MetaTrader5 library is not available in environment")

    # Make request with valid minimum count
    response = client.post('/api/mt5/fetch_candles', json={'symbol': 'XAUUSD', 'timeframe': 'H1', 'count': 520})
    assert response.status_code == 200

    # Check terminal connection directly
    term_info = mt5.terminal_info()
    assert term_info is not None, "MT5 terminal_info() should not be None (session severed!)"
    assert term_info.connected is True, "MT5 terminal should still be connected to broker"
    print(f"\n[PASS] Verified MT5 session preservation: connection active to {term_info.name}.")


def test_mt5_adaptive_history_large_request(client):
    """Verify requesting 5,000 candles adapts properly with graceful fallback and correct CSV naming"""
    if not MT5_AVAILABLE:
        pytest.skip("MetaTrader5 library is not available in environment")

    payload = {
        'symbol': 'XAUUSD',
        'timeframe': 'H1',
        'count': 5000
    }
    response = client.post('/api/mt5/fetch_candles', json=payload)
    assert response.status_code == 200
    data = response.get_json()

    assert data.get('success') is True
    actual_count = data.get('actual_count')
    assert actual_count >= 520, f"Expected at least 520 candles, got {actual_count}"
    
    # Check CSV backup file name format: {symbol}_{timeframe}_{actual_count}.csv
    file_name = data.get('file_name')
    expected_suffix = f"_{actual_count}.csv"
    assert file_name.endswith(expected_suffix), f"File name {file_name} should end with {expected_suffix}"
    assert os.path.exists(data.get('file_path')), "Backup CSV file must exist on disk"
    print(f"\n[PASS] Successfully fetched {actual_count} candles for XAUUSD (H1).")


def test_mt5_adaptive_fallback_warning(client):
    """Verify requesting more candles than broker has returns 200 with warning and actual_count"""
    if not MT5_AVAILABLE:
        pytest.skip("MetaTrader5 library is not available in environment")

    # BCHUSD D1 has ~3,037 bars, requesting 5000 triggers adaptive fallback with warning
    payload = {
        'symbol': 'BCHUSD',
        'timeframe': 'D1',
        'count': 5000
    }
    response = client.post('/api/mt5/fetch_candles', json=payload)
    assert response.status_code == 200
    data = response.get_json()

    assert data.get('success') is True
    actual_count = data.get('actual_count')
    assert 520 <= actual_count < 5000, f"Expected 520 <= count < 5000, got {actual_count}"
    assert data.get('warning') is not None, "Warning field must be present when actual_count < requested count"
    assert f"tối đa {actual_count} nến" in data['warning']
    assert data['file_name'].endswith(f"_{actual_count}.csv")
    print(f"\n[PASS] Verified adaptive fallback warning: requested 5000, actual={actual_count}, file={data['file_name']}")


def test_mt5_insufficient_history_handling(client):
    """Verify request with insufficient history (< 520 bars) returns 400 with friendly message"""
    if not MT5_AVAILABLE:
        pytest.skip("MetaTrader5 library is not available in environment")

    # Requesting count=10 or a symbol/timeframe with very few bars should trigger minimum threshold check
    payload = {
        'symbol': 'XAUUSD',
        'timeframe': 'H1',
        'count': 10  # Less than 520
    }
    response = client.post('/api/mt5/fetch_candles', json=payload)
    assert response.status_code == 400
    data = response.get_json()

    assert 'error' in data
    assert 'không đủ mức tối thiểu 520 nến' in data['error']
    print("\n[PASS] Insufficient candles error handled gracefully (status 400 with friendly message).")


if __name__ == '__main__':
    pytest.main(['-v', __file__])

