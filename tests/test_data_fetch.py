"""
Tests for Dual-Source Data Engine (MT5 + yfinance fallback) in Kronos.
Verifies Forex/Gold data retrieval via MT5 and US Stocks (CFDs) via yfinance.
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from webui.data_engine import (
    fetch_candles,
    CandleFetchResult,
    clean_ticker_for_yfinance,
    is_likely_us_stock,
    normalize_timeframe,
    get_yfinance_period,
    fetch_yfinance_candles,
    fetch_mt5_candles
)


def test_clean_ticker_for_yfinance():
    """Verify broker-specific symbol cleanup into standard Yahoo Finance tickers."""
    assert clean_ticker_for_yfinance("#AAPL") == "AAPL"
    assert clean_ticker_for_yfinance("AAPL.us") == "AAPL"
    assert clean_ticker_for_yfinance("AAPL.US") == "AAPL"
    assert clean_ticker_for_yfinance("NVDA_i") == "NVDA"
    assert clean_ticker_for_yfinance("MSFTm") == "MSFT"
    assert clean_ticker_for_yfinance("TSLA") == "TSLA"
    assert clean_ticker_for_yfinance("BRK.B") == "BRK-B"


def test_is_likely_us_stock():
    """Verify heuristic classification of US stock tickers."""
    assert is_likely_us_stock("#AAPL") is True
    assert is_likely_us_stock("AAPL.us") is True
    assert is_likely_us_stock("NVDA") is True
    assert is_likely_us_stock("MSFT") is True
    assert is_likely_us_stock("TSLA") is True
    # Non-stock assets should return False
    assert is_likely_us_stock("XAUUSD") is False
    assert is_likely_us_stock("EURUSD") is False
    assert is_likely_us_stock("BTCUSD") is False


def test_fetch_candles_forex_mt5():
    """
    Test candlestick retrieval for Forex / Metals (XAUUSD, EURUSD).
    When MT5 is connected, should retrieve candles from MT5 broker.
    """
    res_gold = fetch_candles("XAUUSD", "H1", 64)
    assert res_gold.df is not None
    assert len(res_gold.df) >= 32
    assert res_gold.source in ("mt5", "cache")
    assert all(col in res_gold.df.columns for col in ['time', 'open', 'high', 'low', 'close', 'tick_volume'])
    assert res_gold.df['time'].dt.tz is None

    res_eur = fetch_candles("EURUSD", "H1", 64)
    assert res_eur.df is not None
    assert len(res_eur.df) >= 32
    assert res_eur.source in ("mt5", "cache")


def test_fetch_candles_us_stocks_yfinance():
    """
    Test candlestick retrieval for US Stocks (AAPL, NVDA).
    Should automatically fallback to Yahoo Finance (yfinance) real market data.
    """
    res_aapl = fetch_candles("AAPL", "H1", 100)
    assert res_aapl.df is not None
    assert len(res_aapl.df) >= 100
    assert res_aapl.source == "yfinance"
    assert res_aapl.symbol == "AAPL"
    assert all(col in res_aapl.df.columns for col in ['time', 'open', 'high', 'low', 'close', 'tick_volume'])
    assert res_aapl.df['time'].dt.tz is None
    assert float(res_aapl.df['close'].iloc[-1]) > 0

    res_nvda = fetch_candles("NVDA", "H1", 100)
    assert res_nvda.df is not None
    assert len(res_nvda.df) >= 100
    assert res_nvda.source == "yfinance"
    assert res_nvda.symbol == "NVDA"
    assert float(res_nvda.df['close'].iloc[-1]) > 0


def test_fetch_candles_broker_variants():
    """
    Test broker CFD formatting variants (#AAPL, MSFT.us, NVDA_i).
    Verifies that prefixes and suffixes are cleanly resolved to fetch real data.
    """
    res_hash = fetch_candles("#AAPL", "H1", 64)
    assert res_hash.df is not None
    assert len(res_hash.df) >= 32
    assert res_hash.source in ("mt5", "yfinance")

    res_us = fetch_candles("MSFT.us", "H1", 64)
    assert res_us.df is not None
    assert len(res_us.df) >= 32
    assert res_us.source in ("mt5", "yfinance")


def test_fetch_candles_invalid_symbol_returns_none():
    """
    Test that a completely non-existent ticker returns None and source='none'
    without raising uncaught exceptions.
    """
    res = fetch_candles("NONEXISTENT_TICKER_XYZ_999", "H1", 64)
    assert res.df is None
    assert res.source == "none"


@pytest.fixture
def client():
    """Create Flask test client."""
    import webui.app as app_module
    app_module.app.config['TESTING'] = True
    with app_module.app.test_client() as c:
        yield c


def test_api_calibrate_run_us_stock_yfinance(client, monkeypatch):
    """
    End-to-end integration test:
    POST /api/calibrate/run with US stock symbol AAPL.
    Verifies that real market data is fetched via yfinance and calibration executes with HTTP 200.
    """
    import webui.app as app_module

    class DummyTFM:
        def forecast(self, inputs, freq=None):
            results = []
            for inp in inputs:
                last = inp[-1]
                h_len = 128
                preds = [last * (1.0 + 0.0005 * (i + 1)) for i in range(h_len)]
                results.append(preds)
            return np.array(results), None

    monkeypatch.setattr(app_module, 'tfm', DummyTFM())

    resp = client.post('/api/calibrate/run', json={
        'symbol': 'AAPL',
        'timeframe': 'H1',
        'lookback': 64,
        'horizon': 10,
        'step_size': 10,
        'max_windows': 3,
        'sync': True
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['status'] == 'success'
    assert data['symbol'] == 'AAPL'
    assert 'metrics' in data['profile']
    assert 'slope_gain_k' in data['profile']['metrics']


def test_api_forecast_signal_us_stock_yfinance(client, monkeypatch):
    """
    End-to-end integration test:
    POST /api/forecast/signal with US stock symbol NVDA.
    Verifies that real market data is fetched via yfinance and signal inference succeeds with HTTP 200.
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

    resp = client.post('/api/forecast/signal', json={
        'symbol': 'NVDA',
        'timeframe': 'H1',
        'lookback': 64,
        'horizon': 10,
        'use_calibration': False
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['status'] == 'success'
    assert data['action'] in ('BUY', 'SELL', 'HOLD')
    assert 'metrics' in data
    assert 'execution_levels' in data
    assert 'slope_pct_per_bar' in data['metrics']
    assert 'snr' in data['metrics']


def test_api_calibrate_run_invalid_symbol_returns_422(client):
    """
    POST /api/calibrate/run with invalid symbol returns HTTP 422 with descriptive error JSON.
    """
    resp = client.post('/api/calibrate/run', json={
        'symbol': 'NONEXISTENT_TICKER_XYZ_999',
        'timeframe': 'H1',
        'lookback': 64,
        'horizon': 10,
        'sync': True
    })
    assert resp.status_code == 422
    data = resp.get_json()
    assert data['status'] == 'error'
    assert 'Không thể lấy dữ liệu nến' in data['message']
