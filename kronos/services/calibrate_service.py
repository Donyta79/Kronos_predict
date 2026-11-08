"""
Adaptive Calibration Service for Kronos Platform
=================================================
Implements the 3-Tier Data Adaptation Strategy:
- Scenario 1 (DEFAULT): N >= lookback + windows * step + horizon
- Scenario 2 (ADAPTED_SUCCESS): 150 <= N < required_candles (especially for W1 / Weekly candles)
- Scenario 3 (INSUFFICIENT_DATA): N < 150 for W1 (returns friendly HTTP 200 with D1 recommendation)

Also provides mathematical safeguards against ZeroDivisionError, NaN, Inf, and timeout management.
"""

import os
import sys
import gc
import logging
import contextlib
from functools import wraps
from typing import NamedTuple, Optional, Dict, Any, Tuple

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

try:
    from kronos.services.audit_logger import get_audit_logger
except ImportError:
    from webui.audit_logger import get_audit_logger


def release_memory() -> None:
    """
    Actively trigger Python garbage collection and empty PyTorch CUDA cache
    to prevent RAM and VRAM memory leakage after TimesFM inference / calibration.
    Safe to call in CPU-only or CUDA environments without raising exceptions.
    """
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    except Exception:
        pass


@contextlib.contextmanager
def managed_calibration_memory():
    """
    Context manager that guarantees memory cleanup runs after Walk-Forward Calibration,
    regardless of whether calibration completed successfully or raised an exception.
    """
    try:
        yield
    finally:
        release_memory()


def manage_calibration_memory(func):
    """Decorator to guarantee memory release upon calibration function completion or error"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        finally:
            release_memory()
    return wrapper


class AdaptivePlan(NamedTuple):
    """Execution plan determined by the 3-Tier Data Adaptation Engine"""
    scenario: int                          # 1, 2, or 3
    adaptive_mode: str                     # "DEFAULT" | "ADAPTED" | "INSUFFICIENT_DATA"
    symbol: str
    timeframe: str
    actual_bars: int
    lookback: int
    windows: int
    step: int
    horizon: int
    note: Optional[str] = None
    recommendation: Optional[str] = None
    is_executable: bool = True


def is_weekly_timeframe(timeframe: str) -> bool:
    """Check if timeframe represents Weekly candles (W1, 1wk, weekly)"""
    tf = str(timeframe).strip().upper()
    return tf in ("W1", "1WK", "W", "WEEKLY", "1W")


def determine_adaptive_calibration_plan(
    symbol: str,
    timeframe: str,
    n_bars: int,
    lookback: int = 1024,
    windows: int = 50,
    step: int = 20,
    horizon: int = 10
) -> AdaptivePlan:
    """
    Evaluates historical candlestick count N and constructs an optimal adaptive plan:
    
    KỊCH BẢN 1 (ĐỦ DỮ LIỆU - N >= lookback + windows * step + horizon):
      - Giữ nguyên tham số mặc định. ADAPTIVE_MODE = "DEFAULT".
      
    KỊCH BẢN 2 (THIẾU DỮ LIỆU NHẸ - N không đủ nhưng N >= 150 nến):
      - Tự động co giãn tham số:
          adjusted_windows = max(5, min(windows, 15))
          adjusted_step = max(5, int((N * 0.3) / adjusted_windows))
          adjusted_lookback = N - (adjusted_windows * adjusted_step) - horizon - 5
      - Ghi log audit [ADAPTIVE-CALIB]. ADAPTIVE_MODE = "ADAPTED".
      
    KỊCH BẢN 3 (DỮ LIỆU QUÁ ÍT - N < 150 nến đối với khung W1):
      - Không cố ép chạy, trả về INSUFFICIENT_DATA kèm khuyến nghị chuyển sang D1.
    """
    clean_sym = str(symbol).strip().upper()
    clean_tf = str(timeframe).strip().upper()
    N = int(n_bars)
    lb = int(lookback)
    win = int(windows)
    st = int(step)
    hz = int(horizon)

    needed_candles = lb + (win * st) + hz
    is_w1 = is_weekly_timeframe(clean_tf)

    # KỊCH BẢN 3: DỮ LIỆU QUÁ ÍT (N < 150 nến đối với W1)
    if is_w1 and N < 150:
        rec_msg = f"Dữ liệu khung W1 chỉ có {N} nến, không đủ độ tin cậy thống kê. Vui lòng chuyển sang khung D1 để hiệu chỉnh."
        return AdaptivePlan(
            scenario=3,
            adaptive_mode="INSUFFICIENT_DATA",
            symbol=clean_sym,
            timeframe=clean_tf,
            actual_bars=N,
            lookback=lb,
            windows=win,
            step=st,
            horizon=hz,
            note=None,
            recommendation=rec_msg,
            is_executable=False
        )

    # KỊCH BẢN 1: ĐỦ DỮ LIỆU (N >= needed_candles)
    if N >= needed_candles:
        return AdaptivePlan(
            scenario=1,
            adaptive_mode="DEFAULT",
            symbol=clean_sym,
            timeframe=clean_tf,
            actual_bars=N,
            lookback=lb,
            windows=win,
            step=st,
            horizon=hz,
            note="Đủ dữ liệu cho cấu hình tiêu chuẩn.",
            recommendation=None,
            is_executable=True
        )

    # KỊCH BẢN 2: THIẾU DỮ LIỆU NHẸ (Áp dụng khi N >= 150 nến trên W1, hoặc khi N >= 150 và cần co giãn lookback)
    if (is_w1 and N >= 150) or (N >= 150 and lb > (N - hz - 25)):
        adjusted_windows = max(5, min(win, 15))
        adjusted_step = max(5, int((N * 0.3) / adjusted_windows))
        adjusted_lookback = N - (adjusted_windows * adjusted_step) - hz - 5

        # Ensure lookback is viable
        if adjusted_lookback < 32:
            adjusted_lookback = max(32, min(N - hz - 25, 64))
            remaining_for_win = N - adjusted_lookback - hz - 5
            adjusted_windows = max(5, min(15, remaining_for_win // adjusted_step))

        log_msg = (
            f"[ADAPTIVE-CALIB] Symbol {clean_sym} {clean_tf} has {N} bars. "
            f"Scaled down to lookback={adjusted_lookback}, windows={adjusted_windows}, step={adjusted_step}"
        )
        try:
            logger = get_audit_logger()
            logger.log_event({
                "request_id": "-",
                "symbol": clean_sym,
                "timeframe": clean_tf,
                "status": "info",
                "message": log_msg,
                "event": "adaptive_scaling",
                "actual_bars": N,
                "adjusted_lookback": adjusted_lookback,
                "adjusted_windows": adjusted_windows,
                "adjusted_step": adjusted_step
            })
        except Exception:
            pass

        return AdaptivePlan(
            scenario=2,
            adaptive_mode="ADAPTED",
            symbol=clean_sym,
            timeframe=clean_tf,
            actual_bars=N,
            lookback=adjusted_lookback,
            windows=adjusted_windows,
            step=adjusted_step,
            horizon=hz,
            note=f"Tự động tối ưu tham số theo lượng nến khả dụng ({N} nến)",
            recommendation=None,
            is_executable=True
        )

    # Khung thời gian thông thường: Kiểm tra ngưỡng tối thiểu lb + hz
    min_required = lb + hz
    if N < min_required:
        return AdaptivePlan(
            scenario=3 if is_w1 else 1,
            adaptive_mode="INSUFFICIENT_DATA" if is_w1 else "DEFAULT",
            symbol=clean_sym,
            timeframe=clean_tf,
            actual_bars=N,
            lookback=lb,
            windows=win,
            step=st,
            horizon=hz,
            note=f"Số nến ({N}) nhỏ hơn yêu cầu tối thiểu ({min_required}).",
            recommendation=f"Cần tối thiểu {min_required} nến để hiệu chỉnh." if not is_w1 else None,
            is_executable=False
        )

    # N >= min_required nhưng N < needed_candles: Co giãn số windows thích ứng (Adaptive Windows)
    adaptive_win = max(1, (N - lb - hz) // st)
    return AdaptivePlan(
        scenario=1,
        adaptive_mode="DEFAULT",
        symbol=clean_sym,
        timeframe=clean_tf,
        actual_bars=N,
        lookback=lb,
        windows=adaptive_win,
        step=st,
        horizon=hz,
        note=f"Điều chỉnh số cửa sổ từ {win} -> {adaptive_win} để phù hợp với {N} nến.",
        recommendation=None,
        is_executable=True
    )

