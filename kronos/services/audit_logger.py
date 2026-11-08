"""
Audit Logger & Diagnostic Tracing Service for Kronos Time-Series Forecasting Platform
====================================================================================
Provides high-performance, non-blocking structured audit logging, rotating file handlers,
colored console diagnostics, request tracing, and detailed error classification for
TimesFM 2.0 inference, Walk-Forward Calibration, and market data fetching pipelines.
"""

import os
import sys
import json
import time
import uuid
import queue
import logging
import datetime
import traceback
import threading
from logging.handlers import RotatingFileHandler, QueueHandler, QueueListener
from typing import Dict, Any, List, Optional, Tuple, Union

# Optional pydantic import for validation exception typing
try:
    import pydantic
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False


# ANSI Color Codes for Terminal Highlighting
COLOR_RESET = "\033[0m"
COLOR_GREY = "\033[90m"
COLOR_CYAN = "\033[96m"
COLOR_GREEN = "\033[92m"
COLOR_YELLOW = "\033[93m"
COLOR_RED = "\033[91m"
COLOR_MAGENTA = "\033[95m"
COLOR_BOLD = "\033[1m"


class AuditLogFormatter(logging.Formatter):
    """
    Standard log formatter adhering to:
    [YYYY-MM-DD HH:MM:SS] [LEVEL] [REQUEST_ID] [SYMBOL_TF] - Message
    """

    def __init__(self, colorize: bool = False):
        super().__init__()
        self.colorize = colorize

    def format(self, record: logging.LogRecord) -> str:
        # Extract metadata attributes or fallbacks
        req_id = getattr(record, 'request_id', None) or '-'
        sym_tf = getattr(record, 'symbol_tf', None) or '-'
        
        # Format timestamp
        record_time = datetime.datetime.fromtimestamp(record.created)
        time_str = record_time.strftime("%Y-%m-%d %H:%M:%S")

        level_name = record.levelname

        # Format message content
        msg = record.getMessage()

        if self.colorize and sys.stdout.isatty():
            level_color = COLOR_GREEN if record.levelno < logging.WARNING else (
                COLOR_YELLOW if record.levelno < logging.ERROR else COLOR_RED
            )
            return (
                f"{COLOR_GREY}[{time_str}]{COLOR_RESET} "
                f"{level_color}[{level_name:<5}]{COLOR_RESET} "
                f"{COLOR_CYAN}[{req_id}]{COLOR_RESET} "
                f"{COLOR_MAGENTA}[{sym_tf}]{COLOR_RESET} - "
                f"{msg}"
            )
        else:
            return f"[{time_str}] [{level_name:<5}] [{req_id}] [{sym_tf}] - {msg}"


class ThreadSafeRotatingFileHandler(RotatingFileHandler):
    """
    Thread-safe RotatingFileHandler that uses reentrant locking and delay=True
    to prevent file locking (WinError 32) and race conditions during high-concurrency log rotation on Windows.
    """

    def __init__(
        self,
        filename: str,
        mode: str = 'a',
        maxBytes: int = 5 * 1024 * 1024,
        backupCount: int = 2,
        encoding: Optional[str] = "utf-8",
        delay: bool = True,
        errors: Optional[str] = None
    ):
        super().__init__(
            filename,
            mode=mode,
            maxBytes=maxBytes,
            backupCount=backupCount,
            encoding=encoding,
            delay=delay,
            errors=errors
        )
        self._rollover_lock = threading.RLock()

    def emit(self, record: logging.LogRecord) -> None:
        """Thread-safe record emission"""
        with self._rollover_lock:
            try:
                super().emit(record)
            except Exception:
                self.handleError(record)

    def doRollover(self) -> None:
        """
        Thread-safe file rotation with graceful stream handling on Windows.
        Safely closes stream before renaming to prevent WinError 32 file-in-use errors.
        """
        with self._rollover_lock:
            try:
                if self.stream:
                    try:
                        self.stream.flush()
                        self.stream.close()
                    except Exception:
                        pass
                    self.stream = None
            except Exception:
                pass

            try:
                super().doRollover()
            except (PermissionError, OSError):
                # On Windows, if a file lock temporarily delays rotation, retry once
                time.sleep(0.02)
                try:
                    super().doRollover()
                except Exception:
                    pass


class AuditLogger:
    """
    Thread-safe, non-blocking Audit Logger backed by an in-memory queue,
    ThreadSafeRotatingFileHandler (5MB max, 2 backups, delay=True), and colored Console handler.
    """

    _instance: Optional["AuditLogger"] = None
    _lock = threading.Lock()

    def __init__(
        self,
        log_file: Optional[str] = None,
        max_bytes: int = 5 * 1024 * 1024,  # Strict 5 MB default
        backup_count: int = 2,              # Strict 2 backups default
        use_queue: bool = True,
        logger_name: Optional[str] = None,
        delay: bool = True
    ):
        if log_file is None:
            # Default to logs/kronos_audit.log at project root
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            log_dir = os.path.join(base_dir, "logs")
            os.makedirs(log_dir, exist_ok=True)
            log_file = os.path.join(log_dir, "kronos_audit.log")
            if logger_name is None:
                logger_name = "kronos.audit"
        else:
            os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
            if logger_name is None:
                logger_name = f"kronos.audit.{uuid.uuid4().hex}"

        self.log_file = os.path.abspath(log_file)
        self.max_bytes = max_bytes
        self.backup_count = backup_count
        self.use_queue = use_queue
        self.logger_name = logger_name
        self.delay = delay
        self._emit_lock = threading.RLock()

        self.logger = logging.getLogger(self.logger_name)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.logger.handlers.clear()

        # 1. Thread-safe Rotating File Handler with delay=True
        self.file_handler = ThreadSafeRotatingFileHandler(
            self.log_file,
            maxBytes=self.max_bytes,
            backupCount=self.backup_count,
            encoding="utf-8",
            delay=self.delay
        )
        self.file_handler.setFormatter(AuditLogFormatter(colorize=False))
        self.file_handler.setLevel(logging.INFO)

        # 2. Console Handler with colors
        self.console_handler = logging.StreamHandler(sys.stdout)
        self.console_handler.setFormatter(AuditLogFormatter(colorize=True))
        self.console_handler.setLevel(logging.INFO)

        # 3. Non-blocking Queue Listener setup
        if self.use_queue:
            self.log_queue: queue.Queue = queue.Queue(-1)
            self.queue_handler = QueueHandler(self.log_queue)
            self.logger.addHandler(self.queue_handler)

            self.listener = QueueListener(
                self.log_queue,
                self.file_handler,
                self.console_handler,
                respect_handler_level=True
            )
            self.listener.start()
        else:
            self.log_queue = None
            self.listener = None
            self.logger.addHandler(self.file_handler)
            self.logger.addHandler(self.console_handler)

    @classmethod
    def get_instance(cls, **kwargs) -> "AuditLogger":
        """Singleton accessor for global audit logger"""
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            return cls._instance

    def log_event(self, event_data: Dict[str, Any], level: int = logging.INFO) -> None:
        """
        Record a structured audit event in a thread-safe, non-blocking manner.
        The event dictionary is JSON serialized into the message payload, keeping the standard bracketed prefix.
        """
        with self._emit_lock:
            req_id = str(event_data.get("request_id") or "-")
            sym = str(event_data.get("symbol") or "-")
            tf = str(event_data.get("timeframe") or "-")
            sym_tf = f"{sym}_{tf}" if (sym != "-" or tf != "-") else "-"

            # Ensure timestamp is set
            if "timestamp" not in event_data:
                event_data["timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # Serialize structured payload to JSON string
            try:
                json_payload = json.dumps(event_data, ensure_ascii=False)
            except Exception:
                json_payload = json.dumps(str(event_data), ensure_ascii=False)

            extra = {
                "request_id": req_id,
                "symbol_tf": sym_tf
            }

            # Select logging severity
            if event_data.get("status") == "error":
                level = max(level, logging.ERROR)

            self.logger.log(level, json_payload, extra=extra)

    def flush(self) -> None:
        """Flush log queues and underlying handlers in a thread-safe manner"""
        with self._emit_lock:
            if self.use_queue and self.listener:
                # Drain queue into handlers
                while not self.log_queue.empty():
                    time.sleep(0.01)
                time.sleep(0.05)
            self.file_handler.flush()
            self.console_handler.flush()

    def shutdown(self) -> None:
        """Stop background queue listener and close handlers safely"""
        with self._emit_lock:
            if self.use_queue and self.listener:
                self.listener.stop()
            self.file_handler.close()
            self.console_handler.close()


def get_audit_logger() -> AuditLogger:
    """Convenience accessor for global AuditLogger instance"""
    return AuditLogger.get_instance()


def sanitize_variable_for_logging(val: Any, max_len: int = 200) -> Any:
    """Convert scalar/collection variables to compact JSON-serializable representations"""
    try:
        import numpy as np
        import pandas as pd

        if isinstance(val, (int, float, bool, str)) or val is None:
            if isinstance(val, str) and len(val) > max_len:
                return val[:max_len] + "... [TRUNCATED]"
            return val
        if isinstance(val, (list, tuple)):
            if len(val) > 10:
                return f"List(len={len(val)}) [{repr(val[:3])} ...]"
            return [sanitize_variable_for_logging(v, max_len=50) for v in val]
        if isinstance(val, dict):
            return {str(k): sanitize_variable_for_logging(v, max_len=50) for k, v in list(val.items())[:10]}
        if isinstance(val, np.ndarray):
            return f"ndarray(shape={val.shape}, dtype={val.dtype})"
        if isinstance(val, pd.DataFrame):
            return f"DataFrame(shape={val.shape}, columns={list(val.columns)})"
        if isinstance(val, pd.Series):
            return f"Series(len={len(val)}, dtype={val.dtype})"
        return str(type(val).__name__)
    except Exception:
        return str(type(val).__name__)


def classify_and_capture_error(
    exc: BaseException,
    local_vars: Optional[Dict[str, Any]] = None,
    context: Optional[str] = None
) -> Dict[str, Any]:
    """
    Intelligently inspects an exception, formats full stack trace,
    captures relevant local variable values, and determines standardized error codes,
    reasons, and actionable suggestions.
    """
    exc_type = type(exc).__name__
    exc_msg = str(exc)
    tb_str = traceback.format_exc()

    # Heuristic error classification
    if isinstance(exc, ZeroDivisionError):
        error_code = "ZERO_DIVISION"
        reason = "Phát hiện phép toán chia cho 0 trong quá trình tính toán sai số, phần trăm hoặc tỷ lệ hồi quy OLS."
        suggestion = "Kiểm tra dữ liệu nến đầu vào có chứa giá trị 0 hoặc mức giá đứng yên hoàn toàn khiến mẫu số bằng 0."
    elif isinstance(exc, IndexError):
        error_code = "SLICING_OUT_OF_BOUNDS"
        reason = f"Chỉ số nến vượt ngoài giới hạn của mảng dữ liệu: {exc_msg}"
        suggestion = "Giảm số lượng max_windows, giảm lookback hoặc tăng số nến lịch sử kéo về từ MT5/yfinance."
    elif isinstance(exc, FloatingPointError) or "nan" in exc_msg.lower():
        error_code = "NAN_VALUE_DETECTED"
        reason = f"Phát hiện giá trị không hợp lệ (NaN hoặc Inf) trong chuỗi nến hoặc đầu ra TimesFM: {exc_msg}"
        suggestion = "Làm sạch dữ liệu nến bằng dropna() hoặc ffill() trước khi nạp vào mô hình TimesFM."
    elif PYDANTIC_AVAILABLE and isinstance(exc, pydantic.ValidationError):
        error_code = "PYDANTIC_VALIDATION_ERROR"
        reason = f"Tham số đầu vào không đúng schema quy định: {exc_msg}"
        suggestion = "Kiểm tra kiểu dữ liệu của symbol (str), timeframe (str), lookback (int), horizon (int) trong request body."
    elif isinstance(exc, ValueError):
        lower_msg = exc_msg.lower()
        if "không đủ" in lower_msg or "insufficient" in lower_msg or "tối thiểu" in lower_msg:
            error_code = "INSUFFICIENT_DATA"
            reason = exc_msg
            suggestion = "Tăng số lượng nến nạp hoặc giảm lookback/horizon để phù hợp với số nến hiện có."
        elif "không thể lấy" in lower_msg or "not found" in lower_msg or "rỗng" in lower_msg:
            error_code = "DATA_NOT_FOUND"
            reason = exc_msg
            suggestion = "Kiểm tra lại ký hiệu mã giao dịch trên MT5 (tiền tố #, hậu tố .us/.raw/m) hoặc kết nối mạng."
        else:
            error_code = "VALUE_ERROR"
            reason = exc_msg
            suggestion = "Kiểm tra lại các tham số đầu vào và tính hợp lệ của chuỗi nến."
    elif isinstance(exc, KeyError):
        error_code = "MISSING_KEY_ERROR"
        reason = f"Thiếu trường dữ liệu bắt buộc trong DataFrame hoặc Dictionary: {exc_msg}"
        suggestion = "Đảm bảo DataFrame có đầy đủ các cột chuẩn hóa 'time', 'open', 'high', 'low', 'close', 'tick_volume'."
    else:
        error_code = "INTERNAL_SERVER_ERROR"
        reason = exc_msg or exc_type
        suggestion = "Kiểm tra log chi tiết trong logs/kronos_audit.log để xác định vị trí phát sinh ngoại lệ."

    # Capture sanitized local variables
    sanitized_locals = {}
    if local_vars:
        for k, v in local_vars.items():
            if k.startswith("_") or k in ("self", "cls"):
                continue
            sanitized_locals[k] = sanitize_variable_for_logging(v)

    return {
        "error_code": error_code,
        "reason": reason,
        "suggestion": suggestion,
        "exception_details": {
            "type": exc_type,
            "message": exc_msg,
            "context": context,
            "traceback": tb_str,
            "local_vars": sanitized_locals
        }
    }


class AuditTracer:
    """
    Contextual Request Tracer that collects metadata throughout the lifecycle
    of a TimesFM inference or Walk-Forward Calibration request, and commits
    a comprehensive audit event to the logger upon completion or failure.
    """

    def __init__(
        self,
        endpoint: str,
        request_id: Optional[str] = None,
        logger: Optional[AuditLogger] = None
    ):
        self.endpoint = endpoint
        self.request_id = request_id or str(uuid.uuid4())
        self.logger = logger or get_audit_logger()
        self.start_wall_time = time.time()
        self.timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self.symbol: str = "-"
        self.timeframe: str = "-"
        self.input_params: Dict[str, Any] = {}
        
        self.data_source: str = "none"
        self.actual_bars_fetched: int = 0
        self.start_time: Optional[str] = None
        self.end_time: Optional[str] = None
        self.data_validation_status: str = "Rỗng"  # "Đủ" | "Thiếu" | "Rỗng"

        self.sliding_steps: Optional[Dict[str, Any]] = None
        self.step_records: List[Dict[str, Any]] = []

        self.status: str = "in_progress"
        self.status_code: int = 200
        self.error_code: Optional[str] = None
        self.reason: Optional[str] = None
        self.suggestion: Optional[str] = None
        self.exception_details: Optional[Dict[str, Any]] = None

    def set_params(self, symbol: str, timeframe: str, **kwargs) -> "AuditTracer":
        """Record input parameters and target instrument"""
        self.symbol = str(symbol).strip().upper() if symbol else "-"
        self.timeframe = str(timeframe).strip().upper() if timeframe else "-"
        self.input_params = dict(kwargs)
        return self

    def record_data_fetch(
        self,
        df: Any,
        source: str = "none",
        min_required: Optional[int] = None
    ) -> "AuditTracer":
        """
        Record candle data retrieval results, timestamps range, and validation status:
        - "Rỗng": if df is None or has 0 rows
        - "Thiếu": if df has rows but fewer than min_required
        - "Đủ": if df meets or exceeds min_required
        """
        self.data_source = str(source).lower()
        if df is None or len(df) == 0:
            self.actual_bars_fetched = 0
            self.start_time = None
            self.end_time = None
            self.data_validation_status = "Rỗng"
            return self

        self.actual_bars_fetched = len(df)
        
        # Determine start and end timestamps
        try:
            if "time" in df.columns:
                self.start_time = str(df["time"].iloc[0])
                self.end_time = str(df["time"].iloc[-1])
            elif "datetime" in df.columns:
                self.start_time = str(df["datetime"].iloc[0])
                self.end_time = str(df["datetime"].iloc[-1])
            else:
                self.start_time = str(df.index[0])
                self.end_time = str(df.index[-1])
        except Exception:
            self.start_time = None
            self.end_time = None

        if min_required is not None and self.actual_bars_fetched < min_required:
            self.data_validation_status = "Thiếu"
        else:
            self.data_validation_status = "Đủ"

        return self

    def record_sliding_step(
        self,
        step_idx: int,
        total_steps: int,
        step_time_ms: float,
        timesfm_time_ms: Optional[float] = None
    ) -> None:
        """Record diagnostic timing for a single Walk-Forward window step"""
        self.step_records.append({
            "step": step_idx,
            "total_steps": total_steps,
            "step_time_ms": round(step_time_ms, 2),
            "timesfm_time_ms": round(timesfm_time_ms, 2) if timesfm_time_ms is not None else None
        })

    def finalize_calibration_steps(
        self,
        actual_windows: int,
        timesfm_total_ms: Optional[float] = None
    ) -> None:
        """Consolidate sliding window performance statistics"""
        avg_step_ms = 0.0
        if self.step_records:
            avg_step_ms = sum(r["step_time_ms"] for r in self.step_records) / len(self.step_records)

        self.sliding_steps = {
            "actual_windows": actual_windows,
            "total_steps_recorded": len(self.step_records),
            "avg_step_time_ms": round(avg_step_ms, 2),
            "timesfm_total_ms": round(timesfm_total_ms, 2) if timesfm_total_ms is not None else None,
            "steps_sample": self.step_records[:10]  # First 10 steps as representative sample
        }

    def record_error(
        self,
        exc: Union[BaseException, str],
        error_code: Optional[str] = None,
        reason: Optional[str] = None,
        suggestion: Optional[str] = None,
        local_vars: Optional[Dict[str, Any]] = None,
        status_code: int = 500
    ) -> Dict[str, Any]:
        """
        Record failure diagnostics, format stack trace, and prepare standardized JSON error response.
        """
        self.status = "error"
        self.status_code = status_code

        if isinstance(exc, BaseException):
            diag = classify_and_capture_error(exc, local_vars=local_vars, context=self.endpoint)
            self.error_code = error_code or diag["error_code"]
            self.reason = reason or diag["reason"]
            self.suggestion = suggestion or diag["suggestion"]
            self.exception_details = diag["exception_details"]
        else:
            self.error_code = error_code or "APPLICATION_ERROR"
            self.reason = reason or str(exc)
            self.suggestion = suggestion or "Kiểm tra lại cấu hình và dữ liệu đầu vào."
            self.exception_details = {
                "message": str(exc),
                "local_vars": {k: sanitize_variable_for_logging(v) for k, v in (local_vars or {}).items()}
            }

        return self.finish(status_code=status_code)

    def finish(self, status_code: int = 200, summary: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Finalize tracer, compute latency, emit audit event, and return structured event payload.
        """
        latency_ms = round((time.time() - self.start_wall_time) * 1000.0, 2)
        if self.status != "error":
            self.status = "success"
            self.status_code = status_code

        event_payload: Dict[str, Any] = {
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "endpoint": self.endpoint,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "input_params": self.input_params,
            "data_source": self.data_source,
            "actual_bars_fetched": self.actual_bars_fetched,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "data_validation_status": self.data_validation_status,
            "sliding_steps": self.sliding_steps,
            "latency_ms": latency_ms,
            "status": self.status,
            "status_code": self.status_code,
            "error_code": self.error_code,
            "reason": self.reason,
            "suggestion": self.suggestion,
            "exception_details": self.exception_details
        }
        if summary:
            event_payload["summary"] = summary

        # Log event via non-blocking logger
        level = logging.INFO if self.status == "success" else logging.ERROR
        self.logger.log_event(event_payload, level=level)

        return event_payload


class FastAPIAuditMiddleware:
    """
    Standard ASGI Middleware compatible with FastAPI and Starlette.
    Intercepts incoming HTTP requests, extracts or generates X-Request-ID,
    measures total latency_ms, and records structured audit logs.
    """

    def __init__(self, app: Any, logger: Optional[AuditLogger] = None):
        self.app = app
        self.logger = logger or get_audit_logger()

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start_time = time.time()
        headers = dict(scope.get("headers", []))
        
        # Extract X-Request-ID (case-insensitive header lookup)
        req_id = None
        for k, v in headers.items():
            if k.decode("latin1").lower() == "x-request-id":
                req_id = v.decode("latin1")
                break
        if not req_id:
            req_id = str(uuid.uuid4())

        path = scope.get("path", "-")
        method = scope.get("method", "GET")
        status_code_container = [200]

        async def send_wrapper(message: Dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                status_code_container[0] = message.get("status", 200)
                # Inject X-Request-ID header into outgoing response
                resp_headers = list(message.get("headers", []))
                resp_headers.append((b"x-request-id", req_id.encode("latin1")))
                message["headers"] = resp_headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:
            status_code_container[0] = 500
            latency_ms = round((time.time() - start_time) * 1000.0, 2)
            diag = classify_and_capture_error(exc, context=path)
            self.logger.log_event({
                "request_id": req_id,
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "endpoint": path,
                "method": method,
                "status": "error",
                "status_code": 500,
                "latency_ms": latency_ms,
                "error_code": diag["error_code"],
                "reason": diag["reason"],
                "suggestion": diag["suggestion"],
                "exception_details": diag["exception_details"]
            }, level=logging.ERROR)
            raise exc

        latency_ms = round((time.time() - start_time) * 1000.0, 2)
        sc = status_code_container[0]
        status_str = "success" if sc < 400 else "error"
        level = logging.INFO if sc < 400 else logging.WARNING

        self.logger.log_event({
            "request_id": req_id,
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "endpoint": path,
            "method": method,
            "status": status_str,
            "status_code": sc,
            "latency_ms": latency_ms
        }, level=level)


def parse_audit_log_line(line: str) -> Optional[Dict[str, Any]]:
    """
    Utility to parse a raw line from logs/kronos_audit.log.
    Extracts the header fields [TIME] [LEVEL] [REQ_ID] [SYM_TF] and JSON message body.
    """
    clean_line = line.strip()
    if not clean_line or " - " not in clean_line:
        return None

    prefix, msg = clean_line.split(" - ", 1)
    try:
        data = json.loads(msg)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    return {"raw_prefix": prefix, "message": msg}


def read_recent_audit_logs(log_file: Optional[str] = None, max_lines: int = 100) -> List[Dict[str, Any]]:
    """Read recent parsed JSON audit logs from disk"""
    if log_file is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        log_file = os.path.join(base_dir, "logs", "kronos_audit.log")

    if not os.path.exists(log_file):
        return []

    results = []
    with open(log_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
        for line in reversed(lines[-max_lines:]):
            parsed = parse_audit_log_line(line)
            if parsed:
                results.append(parsed)
    return results

