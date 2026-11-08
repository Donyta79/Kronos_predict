"""
Forecast Service & Memory Management for Kronos Time-Series Forecasting Platform
================================================================================
Provides thread-safe inference execution, quantitative trading signal generation,
and robust memory management (Python GC & PyTorch CUDA cache evacuation) to prevent
RAM and VRAM leakage across recurrent forecast and calibration requests.
"""

import os
import sys
import gc
import contextlib
import numpy as np
from functools import wraps
from typing import Dict, Any, List, Optional, Tuple, Union

# Ensure project root is in sys.path
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)


def release_memory() -> None:
    """
    Actively trigger Python garbage collection and empty PyTorch CUDA cache
    to prevent RAM and VRAM memory leakage after TimesFM inference and calibration.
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
def managed_inference_memory():
    """
    Context manager that guarantees memory cleanup runs after inference,
    regardless of whether execution succeeded or encountered an exception.
    """
    try:
        yield
    finally:
        release_memory()


def manage_memory(func):
    """
    Decorator for inference or calibration functions to ensure automatic memory cleanup.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        finally:
            release_memory()
    return wrapper


def run_timesfm_inference(
    model: Any,
    closes: np.ndarray,
    horizon: int,
    normalize_by_last: bool = True
) -> List[float]:
    """
    Executes a single-series TimesFM forecast with guaranteed memory management.
    Never stores intermediate PyTorch tensors in global state.
    
    Args:
        model: TimesFm instance
        closes: Historical closing prices array
        horizon: Number of bars to forecast
        normalize_by_last: Whether to scale prices relative to latest close to preserve momentum
        
    Returns:
        List of forecasted closing prices (Python floats)
    """
    with managed_inference_memory():
        if model is None:
            raise ValueError("TimesFM model instance is None or not loaded")
        
        arr = np.asarray(closes, dtype=np.float32)
        if len(arr) == 0:
            raise ValueError("Historical prices array cannot be empty")
            
        current_price = float(arr[-1])
        if normalize_by_last and current_price > 0 and np.all(arr > 0):
            scaled_input = arr / current_price
            point_forecast, _ = model.forecast([scaled_input], freq=[0])
            preds = (point_forecast[0][:horizon] * current_price).tolist()
            del scaled_input
        else:
            point_forecast, _ = model.forecast([arr], freq=[0])
            preds = point_forecast[0][:horizon].tolist()
            
        del point_forecast
        return preds


def compute_signal_metrics(
    projected_closes: List[float],
    current_price: float,
    horizon: int,
    hist_closes: Optional[np.ndarray] = None,
    digits: int = 4
) -> Dict[str, Any]:
    """
    Computes quantitative trading metrics:
    - Linear regression slope (% per bar) over the forecast horizon
    - Residual uncertainty and Signal-to-Noise Ratio (SNR)
    - Action decision ('STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL')
    - Dynamic stop-loss and take-profit levels with Risk/Reward Ratio
    """
    proj_arr = np.asarray(projected_closes, dtype=np.float64)
    t = np.arange(1, horizon + 1, dtype=np.float64)
    y = (proj_arr - current_price) / max(current_price, 1e-7) * 100.0  # % return relative to current price

    if horizon > 1:
        t_mean, y_mean = np.mean(t), np.mean(y)
        slope_pct_per_bar = float(np.sum((t - t_mean) * (y - y_mean)) / max(np.sum((t - t_mean)**2), 1e-7))
        residuals = y - (y_mean + slope_pct_per_bar * (t - t_mean))
        residual_std = float(np.std(residuals))
    else:
        slope_pct_per_bar = float(y[0])
        residual_std = 0.02

    # Historical volatility if available
    if hist_closes is not None and len(hist_closes) > 1:
        hist_returns = np.diff(hist_closes) / np.maximum(hist_closes[:-1], 1e-7) * 100.0
        hist_vol = float(np.std(hist_returns))
    else:
        hist_vol = 0.5

    uncertainty_sigma_pct = max(residual_std, hist_vol / np.sqrt(max(horizon, 1)), 0.02)
    snr = abs(slope_pct_per_bar) / uncertainty_sigma_pct

    # Determine trading action and confidence
    if slope_pct_per_bar >= 0.10 and snr >= 2.0:
        action = 'STRONG_BUY'
        confidence = 'HIGH'
    elif slope_pct_per_bar >= 0.05 and snr >= 1.2:
        action = 'BUY'
        confidence = 'MEDIUM'
    elif slope_pct_per_bar <= -0.10 and snr >= 2.0:
        action = 'STRONG_SELL'
        confidence = 'HIGH'
    elif slope_pct_per_bar <= -0.05 and snr >= 1.2:
        action = 'SELL'
        confidence = 'MEDIUM'
    else:
        action = 'HOLD'
        confidence = 'LOW'

    # Dynamic SL/TP levels
    target_price = float(proj_arr[-1])
    diff = abs(target_price - current_price)
    
    if action in ('STRONG_BUY', 'BUY'):
        sl_buffer = max(diff * 0.7, current_price * (uncertainty_sigma_pct / 100.0))
        suggested_sl = current_price - sl_buffer
        suggested_tp = current_price + max(diff, sl_buffer * 1.4)
    elif action in ('STRONG_SELL', 'SELL'):
        sl_buffer = max(diff * 0.7, current_price * (uncertainty_sigma_pct / 100.0))
        suggested_sl = current_price + sl_buffer
        suggested_tp = current_price - max(diff, sl_buffer * 1.4)
    else:
        suggested_sl = current_price * 0.99
        suggested_tp = current_price * 1.01

    risk = abs(current_price - suggested_sl)
    reward = abs(suggested_tp - current_price)
    rrr = round(reward / max(risk, 1e-7), 2)

    return {
        'action': action,
        'confidence': confidence,
        'slope_pct_per_bar': round(slope_pct_per_bar, 4),
        'uncertainty_sigma_pct': round(uncertainty_sigma_pct, 4),
        'snr': round(snr, 2),
        'target_price': round(target_price, digits),
        'suggested_sl': round(suggested_sl, digits),
        'suggested_tp': round(suggested_tp, digits),
        'risk_reward_ratio': rrr
    }
