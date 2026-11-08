"""
Unit & Integration Tests for Kronos Audit Logger & Diagnostic Tracing
====================================================================
Tests verify:
1. RotatingFileHandler configuration (10MB, 5 backups, file existence).
2. Standardized bracketed prefix: [YYYY-MM-DD HH:MM:SS] [LEVEL] [REQUEST_ID] [SYMBOL_TF] - Message.
3. Structured JSON payload completeness:
   - request_id, timestamp, symbol, timeframe, input_params
   - data_source, actual_bars_fetched, start_time, end_time
   - data_validation_status ('Đủ' / 'Thiếu' / 'Rỗng')
   - latency_ms, sliding_steps
4. Diagnostic error capture (ZeroDivision, Slicing out of bounds, NaN, etc.).
5. Non-blocking queue buffering & high-throughput performance.
6. Log rotation behavior under high volume.
7. FastAPIAuditMiddleware ASGI integration.
8. Flask API endpoints integration (/api/calibrate/run, /api/forecast/signal).
"""

import os
import sys
import time
import json
import uuid
import pytest
import datetime
import numpy as np
import pandas as pd

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kronos.services.audit_logger import (
    AuditLogger,
    ThreadSafeRotatingFileHandler,
    AuditLogFormatter,
    AuditTracer,
    FastAPIAuditMiddleware,
    get_audit_logger,
    classify_and_capture_error,
    sanitize_variable_for_logging,
    parse_audit_log_line,
    read_recent_audit_logs,
)
from kronos.services.forecast_service import (
    release_memory,
    managed_inference_memory,
    run_timesfm_inference,
    compute_signal_metrics,
)
from webui.app import app
from webui.calibration import WalkForwardCalibrator


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


@pytest.fixture
def sample_df():
    """Generates synthetic 1200 candles DataFrame for testing"""
    dates = pd.date_range("2026-01-01", periods=1200, freq="1h")
    np.random.seed(42)
    price = 2000.0 + np.cumsum(np.random.randn(1200) * 1.5)
    return pd.DataFrame({
        "time": dates,
        "open": price,
        "high": price + 1.0,
        "low": price - 1.0,
        "close": price,
        "tick_volume": 100
    })


def test_audit_logger_file_and_format(tmp_path):
    """Test logger initialization, rotating file creation, and log format."""
    log_file = os.path.join(str(tmp_path), "test_audit.log")
    test_logger = AuditLogger(log_file=log_file, max_bytes=10 * 1024 * 1024, backup_count=5, use_queue=False)

    req_id = str(uuid.uuid4())
    event_data = {
        "request_id": req_id,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "endpoint": "/api/test",
        "symbol": "BTCUSD",
        "timeframe": "H1",
        "input_params": {"lookback": 512, "horizon": 10},
        "data_source": "mt5",
        "actual_bars_fetched": 512,
        "start_time": "2026-01-01 00:00:00",
        "end_time": "2026-01-22 08:00:00",
        "data_validation_status": "Đủ",
        "latency_ms": 12.34,
        "status": "success",
        "status_code": 200
    }

    test_logger.log_event(event_data)
    test_logger.flush()
    test_logger.shutdown()

    assert os.path.exists(log_file)
    with open(log_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    assert len(lines) == 1
    line = lines[0].strip()
    
    # Check format: [YYYY-MM-DD HH:MM:SS] [LEVEL] [REQUEST_ID] [SYMBOL_TF] - Message
    assert f"[{req_id}]" in line
    assert "[BTCUSD_H1]" in line
    assert " - " in line

    parsed = parse_audit_log_line(line)
    assert parsed is not None
    assert parsed["request_id"] == req_id
    assert parsed["symbol"] == "BTCUSD"
    assert parsed["timeframe"] == "H1"
    assert parsed["data_source"] == "mt5"
    assert parsed["data_validation_status"] == "Đủ"
    assert parsed["actual_bars_fetched"] == 512
    assert parsed["latency_ms"] == 12.34


def test_data_validation_status_lifecycle(tmp_path, sample_df):
    """Test data validation status tracking: 'Rỗng', 'Thiếu', 'Đủ'."""
    log_file = os.path.join(str(tmp_path), "validation_audit.log")
    logger = AuditLogger(log_file=log_file, use_queue=False)

    # 1. Rỗng (Empty / None)
    tracer_empty = AuditTracer(endpoint="/api/calibrate/run", logger=logger)
    tracer_empty.set_params("XAUUSD", "H1", lookback=1024, horizon=10)
    tracer_empty.record_data_fetch(df=None, source="none", min_required=1034)
    assert tracer_empty.data_validation_status == "Rỗng"
    assert tracer_empty.actual_bars_fetched == 0
    tracer_empty.record_error("No candles found", error_code="DATA_NOT_FOUND", status_code=422)

    # 2. Thiếu (Insufficient candles)
    short_df = sample_df.iloc[:200]
    tracer_short = AuditTracer(endpoint="/api/calibrate/run", logger=logger)
    tracer_short.set_params("XAUUSD", "H1", lookback=1024, horizon=10)
    tracer_short.record_data_fetch(df=short_df, source="mt5", min_required=1034)
    assert tracer_short.data_validation_status == "Thiếu"
    assert tracer_short.actual_bars_fetched == 200
    tracer_short.record_error("Insufficient candles", error_code="INSUFFICIENT_DATA", status_code=400)

    # 3. Đủ (Sufficient candles)
    tracer_full = AuditTracer(endpoint="/api/calibrate/run", logger=logger)
    tracer_full.set_params("XAUUSD", "H1", lookback=1024, horizon=10)
    tracer_full.record_data_fetch(df=sample_df, source="mt5", min_required=1034)
    assert tracer_full.data_validation_status == "Đủ"
    assert tracer_full.actual_bars_fetched == 1200
    assert tracer_full.start_time is not None
    assert tracer_full.end_time is not None
    tracer_full.finish(status_code=200)

    logger.flush()
    logger.shutdown()

    logs = read_recent_audit_logs(log_file, max_lines=10)
    statuses = [log.get("data_validation_status") for log in logs]
    assert "Đủ" in statuses
    assert "Thiếu" in statuses
    assert "Rỗng" in statuses


def test_diagnostic_error_classification():
    """Test smart error classification, local variable capturing, and suggestion generation."""
    # 1. Zero Division
    try:
        x = 100.0
        y = 0.0
        _ = x / y
    except ZeroDivisionError as e:
        diag = classify_and_capture_error(e, local_vars=locals(), context="OLS Regression")
        assert diag["error_code"] == "ZERO_DIVISION"
        assert "chia cho 0" in diag["reason"].lower()
        assert "mẫu số bằng 0" in diag["suggestion"]
        assert "x" in diag["exception_details"]["local_vars"]

    # 2. Index / Slicing out of bounds
    try:
        arr = [1, 2, 3]
        _ = arr[10]
    except IndexError as e:
        diag = classify_and_capture_error(e, local_vars=locals(), context="Window Slicing")
        assert diag["error_code"] == "SLICING_OUT_OF_BOUNDS"
        assert "giới hạn" in diag["reason"].lower()
        assert "max_windows" in diag["suggestion"]

    # 3. NaN value detection
    try:
        nan_val = float("nan")
        raise FloatingPointError(f"Found NaN value in prediction: {nan_val}")
    except FloatingPointError as e:
        diag = classify_and_capture_error(e, context="TimesFM Model Output")
        assert diag["error_code"] == "NAN_VALUE_DETECTED"
        assert "nan" in diag["reason"].lower()
        assert "dropna" in diag["suggestion"]

    # 4. Insufficient data
    try:
        raise ValueError("Số nến không đủ mức tối thiểu. Cần ít nhất 1034 nến, hiện có 200 nến.")
    except ValueError as e:
        diag = classify_and_capture_error(e)
        assert diag["error_code"] == "INSUFFICIENT_DATA"
        assert "Tăng số lượng nến" in diag["suggestion"]


def test_non_blocking_performance(tmp_path):
    """Test that queue-based logging takes minimal time (< 0.1ms per log call)."""
    log_file = os.path.join(str(tmp_path), "perf_audit.log")
    logger = AuditLogger(log_file=log_file, use_queue=True)

    start_time = time.time()
    num_events = 500
    for i in range(num_events):
        logger.log_event({
            "request_id": f"req-{i}",
            "endpoint": "/api/test",
            "symbol": "XAUUSD",
            "timeframe": "H1",
            "status": "success",
            "iteration": i
        })
    elapsed_ms = (time.time() - start_time) * 1000.0

    # 500 in-memory queue pushes should complete in under 100ms
    assert elapsed_ms < 100.0, f"Logging took too long: {elapsed_ms:.2f}ms for {num_events} events"

    # Wait for queue listener to drain
    logger.flush()
    logger.shutdown()

    logs = read_recent_audit_logs(log_file, max_lines=1000)
    assert len(logs) == num_events


def test_log_rotation_behavior(tmp_path):
    """Test RotatingFileHandler with small maxBytes to ensure rotation and backupCount."""
    log_file = os.path.join(str(tmp_path), "rotate_audit.log")
    # 2 KB per file, max 3 backups
    logger = AuditLogger(log_file=log_file, max_bytes=2048, backup_count=3, use_queue=False)

    for i in range(150):
        logger.log_event({
            "request_id": str(uuid.uuid4()),
            "symbol": "BTCUSD",
            "timeframe": "M15",
            "message": "Long structured message designed to trigger rotation" * 5,
            "index": i
        })

    logger.flush()
    logger.shutdown()

    # Check that backup files exist
    assert os.path.exists(log_file)
    assert os.path.exists(f"{log_file}.1")
    # Ensure backups do not exceed backup_count
    assert not os.path.exists(f"{log_file}.4")


def test_fastapi_audit_middleware(tmp_path):
    """Test FastAPIAuditMiddleware with a standard ASGI application."""
    import asyncio

    log_file = os.path.join(str(tmp_path), "fastapi_audit.log")
    logger = AuditLogger(log_file=log_file, use_queue=False)

    async def mock_asgi_app(scope, receive, send):
        assert scope["type"] == "http"
        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"application/json")]
        })
        await send({
            "type": "http.response.body",
            "body": b'{"status": "ok"}'
        })

    middleware = FastAPIAuditMiddleware(app=mock_asgi_app, logger=logger)

    client_req_id = "custom-client-uuid-777"
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/calibrate/run",
        "headers": [(b"x-request-id", client_req_id.encode("latin1"))]
    }

    sent_messages = []
    async def mock_receive():
        return {"type": "http.request"}

    async def mock_send(msg):
        sent_messages.append(msg)

    async def runner():
        await middleware(scope, mock_receive, mock_send)

    asyncio.run(runner())

    logger.flush()
    logger.shutdown()

    # Check response headers contain x-request-id
    resp_headers = dict(sent_messages[0]["headers"])
    assert b"x-request-id" in resp_headers
    assert resp_headers[b"x-request-id"] == client_req_id.encode("latin1")

    # Check log entry
    logs = read_recent_audit_logs(log_file)
    assert len(logs) == 1
    assert logs[0]["request_id"] == client_req_id
    assert logs[0]["endpoint"] == "/api/calibrate/run"
    assert logs[0]["status"] == "success"
    assert "latency_ms" in logs[0]


def test_flask_endpoint_calibrate_error_tracing(client):
    """Test /api/calibrate/run error response and diagnostic audit logging on invalid symbol."""
    resp = client.post('/api/calibrate/run', json={
        'symbol': 'NON_EXISTENT_COIN_XYZ_999',
        'timeframe': 'H1',
        'lookback': 512,
        'horizon': 10
    })

    assert resp.status_code == 422
    data = resp.get_json()
    assert data["status"] == "error"
    assert "error_code" in data
    assert data["error_code"] == "DATA_NOT_FOUND"
    assert "reason" in data
    assert "suggestion" in data
    assert "request_id" in data
    assert "X-Request-ID" in resp.headers

    # Check global audit log file logs/kronos_audit.log
    get_audit_logger().flush()
    time.sleep(0.05)
    recent = read_recent_audit_logs(max_lines=200)
    matching = [e for e in recent if e.get("request_id") == data["request_id"]]
    assert len(matching) >= 1
    entry = matching[0]
    assert entry["status"] == "error"
    assert entry["status_code"] == 422
    assert entry["error_code"] == "DATA_NOT_FOUND"
    assert entry["data_validation_status"] == "Rỗng"


def test_flask_endpoint_forecast_signal_error_tracing(client):
    """Test /api/forecast/signal error response and diagnostic audit logging."""
    resp = client.post('/api/forecast/signal', json={
        'symbol': 'NON_EXISTENT_COIN_XYZ_999',
        'timeframe': 'H1',
        'lookback': 512,
        'horizon': 10
    })

    assert resp.status_code == 422
    data = resp.get_json()
    assert data["status"] == "error"
    assert "error_code" in data
    assert data["error_code"] == "DATA_NOT_FOUND"
    assert "request_id" in data
    assert "X-Request-ID" in resp.headers

    get_audit_logger().flush()
    time.sleep(0.05)
    recent = read_recent_audit_logs(max_lines=200)
    matching = [e for e in recent if e.get("request_id") == data["request_id"]]
    assert len(matching) >= 1
    entry = matching[0]
    assert entry["status"] == "error"
    assert entry["status_code"] == 422
    assert entry["error_code"] == "DATA_NOT_FOUND"


def test_walk_forward_calibrator_sliding_step_tracing(sample_df):
    """Test that WalkForwardCalibrator records sliding window steps and times via AuditTracer."""
    tracer = AuditTracer(endpoint="/api/calibrate/run")
    tracer.set_params("XAUUSD", "H1", lookback=512, horizon=10, step_size=20, max_windows=5)
    tracer.record_data_fetch(sample_df, source="test", min_required=522)

    calibrator = WalkForwardCalibrator(
        df=sample_df,
        lookback_len=512,
        horizon_len=10,
        step_size=20,
        max_windows=5
    )

    def dummy_predictor(hist, h):
        return np.full(h, hist[-1])

    profile = calibrator.run(
        predictor_fn=dummy_predictor,
        tracer=tracer
    )

    tracer.finish(status_code=200)

    assert profile is not None
    assert tracer.sliding_steps is not None
    assert tracer.sliding_steps["actual_windows"] == 5
    assert tracer.sliding_steps["total_steps_recorded"] == 5
    assert tracer.sliding_steps["avg_step_time_ms"] >= 0.0


def test_thread_safe_logger_defaults_and_delay(tmp_path):
    """Test that default logger settings adhere to 5MB, 2 backups, and delay=True."""
    log_file = os.path.join(str(tmp_path), "default_audit.log")
    logger = AuditLogger(log_file=log_file, use_queue=False)

    # Handler checks
    assert isinstance(logger.file_handler, ThreadSafeRotatingFileHandler)
    assert logger.file_handler.maxBytes == 5 * 1024 * 1024
    assert logger.file_handler.backupCount == 2
    assert logger.file_handler.delay is True

    # File should NOT exist yet because delay=True and no events logged
    assert not os.path.exists(log_file)

    # First event should trigger file opening
    logger.log_event({"request_id": "req-1", "symbol": "EURUSD", "timeframe": "H1", "status": "success"})
    logger.flush()
    logger.shutdown()

    assert os.path.exists(log_file)
    with open(log_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    assert len(lines) == 1
    assert "EURUSD_H1" in lines[0]


def test_concurrent_multithreaded_logging(tmp_path):
    """Test thread-safe concurrent logging across multiple threads without file-locking crashes."""
    import threading

    log_file = os.path.join(str(tmp_path), "concurrent_audit.log")
    logger = AuditLogger(log_file=log_file, max_bytes=5 * 1024 * 1024, backup_count=2, use_queue=True)

    num_threads = 10
    events_per_thread = 30
    errors = []

    def worker(thread_idx: int):
        try:
            for i in range(events_per_thread):
                logger.log_event({
                    "request_id": f"thread-{thread_idx}-req-{i}",
                    "symbol": "BTCUSD",
                    "timeframe": "M5",
                    "thread_idx": thread_idx,
                    "event_idx": i,
                    "status": "success"
                })
                time.sleep(0.001)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    logger.flush()
    logger.shutdown()

    assert len(errors) == 0, f"Concurrent logging encountered errors: {errors}"
    logs = read_recent_audit_logs(log_file, max_lines=500)
    assert len(logs) == num_threads * events_per_thread


def test_memory_management_and_cleanup():
    """Test release_memory, managed_inference_memory, and run_timesfm_inference memory protection."""
    # 1. release_memory does not throw
    release_memory()

    # 2. Context manager guarantees execution
    cleaned = False
    try:
        with managed_inference_memory():
            dummy_arr = np.ones((100, 100))
            cleaned = True
    except Exception:
        pass
    assert cleaned is True

    # 3. compute_signal_metrics produces correct structure
    metrics = compute_signal_metrics(
        projected_closes=[100.0, 101.0, 102.0, 103.0, 104.0],
        current_price=100.0,
        horizon=5,
        digits=2
    )
    assert metrics["action"] in ("STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL")
    assert metrics["confidence"] in ("HIGH", "MEDIUM", "LOW")
    assert "suggested_sl" in metrics
    assert "suggested_tp" in metrics
    assert "risk_reward_ratio" in metrics

