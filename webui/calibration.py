"""
Walk-Forward Backtesting & Auto-Calibration Module for TimesFM 2.0
===================================================================
Provides statistical residual error analysis, directional accuracy tracking,
systematic bias correction (mu_bias), dynamic slope gain adjustment (k factor),
and empirical quantile uncertainty bounds for financial time-series forecasting.
"""

import os
import json
import time
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Callable, Tuple

try:
    from kronos.services.forecast_service import release_memory
except ImportError:
    try:
        from webui.forecast_service import release_memory
    except ImportError:
        def release_memory():
            import gc
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


class WalkForwardCalibrator:
    """
    Executes walk-forward rolling window backtests over historical OHLCV data,
    evaluating prediction accuracy against future ground truth, and deriving
    optimal auto-calibration parameters.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        lookback_len: int = 1024,
        horizon_len: int = 10,
        step_size: int = 20,
        max_windows: Optional[int] = None
    ):
        """
        Args:
            df: Historical candlestick DataFrame (must contain 'close' column)
            lookback_len: Context window size for model input (e.g. 512 or 1024)
            horizon_len: Forecast horizon length to evaluate (e.g. 10 or 20)
            step_size: Stride of the sliding window (e.g. 10 or 20 candles)
            max_windows: Maximum number of windows to evaluate (None for all available)
        """
        if df is None or len(df) == 0:
            raise ValueError("DataFrame cannot be empty")
        if 'close' not in df.columns:
            raise ValueError("DataFrame must contain 'close' column")

        self.df = df.copy()
        self.lookback_len = int(lookback_len)
        self.horizon_len = int(horizon_len)
        self.step_size = max(1, int(step_size))
        self.max_windows = int(max_windows) if max_windows and max_windows > 0 else None

    def get_window_indices(self) -> List[int]:
        """
        Calculate valid split indices i for sliding windows.
        History window: [i - lookback_len : i]
        Future ground truth: [i : i + horizon_len]
        """
        total_len = len(self.df)
        min_required = self.lookback_len + self.horizon_len
        if total_len < min_required:
            raise ValueError(
                f"Dữ liệu cần tối thiểu {min_required} nến (lookback {self.lookback_len} + horizon {self.horizon_len}), "
                f"nhưng chỉ có {total_len} nến."
            )

        indices = list(range(self.lookback_len, total_len - self.horizon_len + 1, self.step_size))
        if self.max_windows and len(indices) > self.max_windows:
            # Retain the most recent max_windows
            indices = indices[-self.max_windows:]
        return indices

    def run(
        self,
        predictor_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
        progress_callback: Optional[Callable[[int, int, float, float, str], None]] = None,
        batch_predictor_fn: Optional[Callable[[List[np.ndarray], int], List[np.ndarray]]] = None,
        batch_size: int = 10,
        tracer: Optional[Any] = None,
        timeout_seconds: float = 30.0
    ) -> Dict[str, Any]:
        """
        Execute walk-forward rolling backtesting loop.

        Args:
            predictor_fn: Function taking (history_closes: np.ndarray, horizon: int) -> predicted_closes: np.ndarray
            progress_callback: Optional callback(current_step, total_steps, pct, eta_seconds, message)
            batch_predictor_fn: Optional batched inference function taking (list_of_histories, horizon) -> list_of_predictions
            batch_size: Chunk size for batched inference (default 10)
            tracer: Optional AuditTracer instance
            timeout_seconds: Maximum allowed execution time in seconds (default 30.0s)

        Returns:
            Dictionary containing analytics, bias, gain factor, quantiles, and performance metrics.
        """
        if predictor_fn is None and batch_predictor_fn is None:
            raise ValueError("Either predictor_fn or batch_predictor_fn must be provided")

        closes = self.df['close'].values.astype(np.float64)
        indices = self.get_window_indices()
        total_steps = len(indices)
        if total_steps == 0:
            raise ValueError("Không có cửa sổ hợp lệ nào để kiểm thử.")

        window_metrics = []
        all_abs_errors = []
        all_sq_errors = []
        all_pct_errors = []
        all_rel_base_errors = []

        delta_actuals = []
        delta_preds = []
        directional_matches = 0

        start_time = time.time()
        effective_batch_size = max(1, batch_size) if batch_predictor_fn else 1
        total_pred_time_ms = 0.0
        partial_calibration = False

        for b_start in range(0, total_steps, effective_batch_size):
            # Check timeout before executing batch
            if timeout_seconds > 0 and (time.time() - start_time) > timeout_seconds and len(window_metrics) > 0:
                partial_calibration = True
                print(f"[WalkForwardCalibrator] Timeout reached (> {timeout_seconds}s) at step {b_start}/{total_steps}. Using partial calibration across {len(window_metrics)} completed windows.")
                break

            b_end = min(b_start + effective_batch_size, total_steps)
            b_indices = indices[b_start:b_end]

            batch_histories = [closes[s_idx - self.lookback_len : s_idx] for s_idx in b_indices]
            t_pred_start = time.time()
            if batch_predictor_fn is not None:
                batch_preds = batch_predictor_fn(batch_histories, self.horizon_len)
            else:
                batch_preds = [predictor_fn(h, self.horizon_len) for h in batch_histories]
            pred_dur_ms = (time.time() - t_pred_start) * 1000.0
            total_pred_time_ms += pred_dur_ms

            for i_sub, split_idx in enumerate(b_indices):
                step_calc_start = time.time()
                idx_step = b_start + i_sub
                step_num = idx_step + 1

                # 1. Past context and future ground truth
                history_closes = batch_histories[i_sub]
                actual_closes = closes[split_idx : split_idx + self.horizon_len]
                baseline_price = float(history_closes[-1])

                # 2. Extract model forecast
                raw_pred = batch_preds[i_sub]
                pred_closes = np.array(raw_pred, dtype=np.float64)
                if len(pred_closes) < self.horizon_len:
                    # Pad if shorter
                    pad_len = self.horizon_len - len(pred_closes)
                    pred_closes = np.pad(pred_closes, (0, pad_len), 'edge')
                else:
                    pred_closes = pred_closes[:self.horizon_len]

                # Sanitize NaN/Inf in predictions
                pred_closes = np.nan_to_num(pred_closes, nan=baseline_price, posinf=baseline_price, neginf=baseline_price)

                # 3. Compute point-by-point errors with epsilon safeguard
                epsilon = 1e-7
                err_diff = pred_closes - actual_closes
                abs_err = np.abs(err_diff)
                sq_err = err_diff ** 2
                
                # Avoid divide-by-zero for percentage error
                denom = np.where(np.abs(actual_closes) > epsilon, actual_closes, epsilon)
                pct_err = (err_diff / denom) * 100.0
                
                base_denom = baseline_price if abs(baseline_price) > epsilon else epsilon
                rel_base_err = err_diff / base_denom

                all_abs_errors.extend(abs_err.tolist())
                all_sq_errors.extend(sq_err.tolist())
                all_pct_errors.extend(pct_err.tolist())
                all_rel_base_errors.extend(rel_base_err.tolist())

                # 4. Directional analysis at horizon terminal point
                d_actual = actual_closes[-1] - baseline_price
                d_pred = pred_closes[-1] - baseline_price
                delta_actuals.append(d_actual)
                delta_preds.append(d_pred)

                is_match = False
                if (d_actual > 0 and d_pred > 0) or (d_actual < 0 and d_pred < 0):
                    is_match = True
                    directional_matches += 1
                elif abs(d_actual) < 1e-6 and abs(d_pred) < 1e-6:
                    is_match = True
                    directional_matches += 1

                window_metrics.append({
                    'window_index': idx_step,
                    'split_index': split_idx,
                    'baseline_price': baseline_price,
                    'actual_terminal': float(actual_closes[-1]),
                    'pred_terminal': float(pred_closes[-1]),
                    'actual_change': float(d_actual),
                    'pred_change': float(d_pred),
                    'directional_match': is_match,
                    'window_mae': float(np.mean(abs_err)),
                    'window_mape': float(np.mean(np.abs(pct_err)))
                })

                # Calculate ETA
                elapsed = time.time() - start_time
                avg_step_time = elapsed / step_num
                remaining_steps = total_steps - step_num
                eta_seconds = remaining_steps * avg_step_time
                pct_complete = (step_num / total_steps) * 100.0

                if progress_callback:
                    msg = f"Đang kiểm thử đoạn {step_num}/{total_steps} (Mốc nến {split_idx})..."
                    progress_callback(step_num, total_steps, pct_complete, eta_seconds, msg)

                if tracer:
                    calc_dur_ms = (time.time() - step_calc_start) * 1000.0
                    per_pred_ms = pred_dur_ms / max(1, len(b_indices))
                    tracer.record_sliding_step(
                        step_idx=step_num,
                        total_steps=total_steps,
                        step_time_ms=calc_dur_ms + per_pred_ms,
                        timesfm_time_ms=per_pred_ms
                    )

            # Active memory release after each batch of predictions
            del batch_histories
            del batch_preds
            release_memory()

        if tracer:
            tracer.finalize_calibration_steps(
                actual_windows=len(window_metrics),
                timesfm_total_ms=total_pred_time_ms
            )

        completed_windows = len(window_metrics)
        if completed_windows == 0:
            raise ValueError("Không có cửa sổ nào hoàn tất kiểm thử.")

        # 5. Global statistical aggregation with NaN/Inf cleaning
        clean_abs = [e for e in all_abs_errors if not (np.isnan(e) or np.isinf(e))]
        clean_sq = [e for e in all_sq_errors if not (np.isnan(e) or np.isinf(e))]
        clean_pct = [e for e in all_pct_errors if not (np.isnan(e) or np.isinf(e))]
        clean_rel_base = [e for e in all_rel_base_errors if not (np.isnan(e) or np.isinf(e))]

        mae = float(np.mean(clean_abs)) if clean_abs else 0.0
        rmse = float(np.sqrt(np.mean(clean_sq))) if clean_sq else 0.0
        mape = float(np.mean(np.abs(clean_pct))) if clean_pct else 0.0

        dir_accuracy_pct = float((directional_matches / completed_windows) * 100.0) if completed_windows > 0 else 0.0

        # Systematic Bias (mu_bias):
        # Mean fractional error relative to baseline price with [-10.0, 10.0] clip safeguard
        bias_ratio = float(np.mean(clean_rel_base)) if clean_rel_base else 0.0
        bias_pct = float(np.mean(clean_pct)) if clean_pct else 0.0
        bias_pct = float(np.clip(bias_pct, -10.0, 10.0))

        # Dynamic Slope Gain Factor (k):
        # Solved via OLS: Delta_actual = k * Delta_pred with epsilon=1e-7 and clipping
        da_arr = np.nan_to_num(np.array(delta_actuals, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        dp_arr = np.nan_to_num(np.array(delta_preds, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        epsilon = 1e-7
        denom_k = float(np.sum(dp_arr ** 2))
        if denom_k < epsilon:
            k_raw = 1.0
        else:
            k_raw = float(np.sum(da_arr * dp_arr) / (denom_k + epsilon))

        # Clip k into reasonable range [-10.0, 10.0] then to safe operational bounds [0.1, 3.5]
        k_raw = float(np.clip(k_raw, -10.0, 10.0))
        k_factor = float(np.clip(k_raw, 0.1, 3.5))

        # Empirical Quantiles of relative error
        if clean_rel_base:
            q05_ratio = float(np.percentile(clean_rel_base, 5))
            q50_ratio = float(np.percentile(clean_rel_base, 50))
            q95_ratio = float(np.percentile(clean_rel_base, 95))
        else:
            q05_ratio, q50_ratio, q95_ratio = -0.01, 0.0, 0.01

        if clean_pct:
            q05_pct = float(np.percentile(clean_pct, 5))
            q50_pct = float(np.percentile(clean_pct, 50))
            q95_pct = float(np.percentile(clean_pct, 95))
        else:
            q05_pct, q50_pct, q95_pct = -1.0, 0.0, 1.0

        elapsed_total = time.time() - start_time

        bias_desc = "Cân bằng (Neutral)"
        if bias_pct > 0.05:
            bias_desc = f"Đoán già (+{bias_pct:.2f}% trên giá thực tế)"
        elif bias_pct < -0.05:
            bias_desc = f"Đoán non ({bias_pct:.2f}% dưới giá thực tế)"

        profile = {
            'created_at': pd.Timestamp.now().isoformat(),
            'lookback_len': self.lookback_len,
            'horizon_len': self.horizon_len,
            'step_size': self.step_size,
            'total_windows_tested': completed_windows,
            'total_windows_planned': total_steps,
            'partial_calibration': partial_calibration,
            'total_points_evaluated': len(clean_abs),
            'execution_time_seconds': round(elapsed_total, 2),
            'metrics': {
                'mae': round(mae, 4),
                'rmse': round(rmse, 4),
                'mape': round(mape, 2),
                'directional_accuracy': round(dir_accuracy_pct / 100.0, 4),
                'directional_accuracy_pct': round(dir_accuracy_pct, 2),
                'systematic_bias_pct': round(bias_pct, 4),
                'slope_gain_k': round(k_factor, 4),
                'directional_matches': directional_matches,
                'total_directions': completed_windows
            },
            'calibration_factors': {
                'systematic_bias_pct': round(bias_pct, 4),
                'systematic_bias_ratio': round(bias_ratio, 6),
                'bias_description': bias_desc,
                'slope_gain_k': round(k_factor, 4),
                'slope_gain_raw': round(k_raw, 4),
                'quantile_p05_ratio': round(q05_ratio, 6),
                'quantile_p50_ratio': round(q50_ratio, 6),
                'quantile_p95_ratio': round(q95_ratio, 6),
                'quantile_p05_pct': round(q05_pct, 3),
                'quantile_p50_pct': round(q50_pct, 3),
                'quantile_p95_pct': round(q95_pct, 3)
            },
            'sample_windows': window_metrics[-10:] if len(window_metrics) > 10 else window_metrics
        }

        release_memory()
        return profile


def apply_calibration(
    raw_predictions: List[float],
    baseline_price: float,
    profile: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Applies statistical calibration (bias correction and slope gain) to raw forecast points.

    Formula:
        calibrated_y = baseline_price + k * (raw_y - baseline_price) - (bias_ratio * baseline_price)
    
    Equivalent to:
        calibrated_y = raw_y - (bias_ratio * baseline_price) + (k - 1) * (raw_y - baseline_price)

    Args:
        raw_predictions: Array or list of raw model predicted prices [y1, y2, ..., yH]
        baseline_price: Most recent historical close price (P_current)
        profile: Calibration profile dict with 'calibration_factors'

    Returns:
        Dict with:
          - 'calibrated': list of calibrated price points
          - 'upper_bound': list of upper empirical quantile bounds (95% confidence)
          - 'lower_bound': list of lower empirical quantile bounds (5% confidence)
          - 'bias_applied_pts': points subtracted for bias
          - 'gain_k_applied': gain multiplier applied
    """
    if not raw_predictions:
        return {
            'calibrated': [],
            'upper_bound': [],
            'lower_bound': [],
            'bias_applied_pts': 0.0,
            'gain_k_applied': 1.0
        }

    factors = profile.get('calibration_factors', {}) if profile else {}
    metrics = profile.get('metrics', {}) if profile else {}

    # Extract bias ratio: check calibration_factors, then metrics
    if 'systematic_bias_ratio' in factors:
        bias_ratio = float(factors['systematic_bias_ratio'])
    elif 'systematic_bias_pct' in metrics:
        bias_ratio = float(metrics['systematic_bias_pct']) / 100.0
    elif 'systematic_bias_pct' in factors:
        bias_ratio = float(factors['systematic_bias_pct']) / 100.0
    else:
        bias_ratio = 0.0

    # Extract slope gain k: check calibration_factors, then metrics
    if 'slope_gain_k' in factors:
        k = float(factors['slope_gain_k'])
    elif 'slope_gain_k' in metrics:
        k = float(metrics['slope_gain_k'])
    else:
        k = 1.0

    q05 = float(factors.get('quantile_p05_ratio', -0.01))
    q95 = float(factors.get('quantile_p95_ratio', 0.01))

    base_p = float(baseline_price)
    if abs(base_p) < 1e-7:
        base_p = 1e-7

    raw_arr = np.nan_to_num(np.array(raw_predictions, dtype=np.float64), nan=base_p, posinf=base_p, neginf=base_p)

    # Apply mathematical calibration formula
    # 1. Delta from baseline
    delta_raw = raw_arr - base_p
    # 2. Scale delta by gain k and subtract bias
    calibrated_arr = base_p + (k * delta_raw) - (bias_ratio * base_p)
    calibrated_arr = np.nan_to_num(calibrated_arr, nan=base_p, posinf=base_p, neginf=base_p)

    # Uncertainty bounds based on empirical quantiles
    # error is (pred - actual) / base_p, so actual = pred - error * base_p
    # 95th percentile error gives the lower actual bound, 5th gives upper
    upper_bound = calibrated_arr - (q05 * base_p)
    lower_bound = calibrated_arr - (q95 * base_p)

    # Ensure upper >= lower
    clean_upper = np.nan_to_num(np.maximum(upper_bound, lower_bound), nan=base_p * 1.01, posinf=base_p * 1.01, neginf=base_p * 1.01)
    clean_lower = np.nan_to_num(np.minimum(upper_bound, lower_bound), nan=base_p * 0.99, posinf=base_p * 0.99, neginf=base_p * 0.99)

    return {
        'calibrated': [float(x) for x in calibrated_arr],
        'upper_bound': [float(x) for x in clean_upper],
        'lower_bound': [float(x) for x in clean_lower],
        'bias_applied_pts': float(bias_ratio * base_p),
        'gain_k_applied': k,
        'baseline_price': base_p
    }


def get_metadata_profile_filename(
    symbol: str,
    timeframe: str,
    lookback: int = 1024,
    horizon: int = 10,
    step_size: int = 20,
    max_windows: int = 50
) -> str:
    """
    Generate standard profile filename:
    calib_{symbol}_{timeframe}_L{lookback}_H{horizon}_S{step}_W{windows}.json
    """
    clean_sym = symbol.strip().upper().replace('/', '_')
    clean_tf = timeframe.strip().upper()
    w_str = str(max_windows) if max_windows and int(max_windows) > 0 else "all"
    return f"calib_{clean_sym}_{clean_tf}_L{lookback}_H{horizon}_S{step_size}_W{w_str}.json"


def get_profile_filename(symbol: str, timeframe: str) -> str:
    """Generate legacy filename for calibration profile"""
    clean_sym = symbol.strip().upper().replace('/', '_')
    clean_tf = timeframe.strip().upper()
    return f"calibration_profile_{clean_sym}_{clean_tf}.json"


def save_calibration_profile(
    profile: Dict[str, Any],
    symbol: str,
    timeframe: str,
    lookback: Optional[int] = None,
    horizon: Optional[int] = None,
    step_size: Optional[int] = None,
    max_windows: Optional[int] = None,
    base_dir: Optional[str] = None
) -> str:
    """
    Save calibration profile to disk in standard format:
    data/profiles/calib_{symbol}_{timeframe}_L{lookback}_H{horizon}_S{step}_W{windows}.json

    Also saves backward-compatible mirrors:
    - data/profiles/calib_{symbol}_{timeframe}_latest.json
    - data/calibration/calibration_profile_{symbol}_{timeframe}.json
    """
    clean_sym = symbol.strip().upper().replace('/', '_')
    clean_tf = timeframe.strip().upper()

    lb = int(lookback or profile.get('lookback_len', 1024))
    hz = int(horizon or profile.get('horizon_len', 10))
    st = int(step_size or profile.get('step_size', 20))
    win = int(max_windows or profile.get('total_windows_tested', 50))

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_profiles_dir = base_dir if base_dir else os.path.join(root_dir, 'data', 'profiles')
    os.makedirs(target_profiles_dir, exist_ok=True)

    filename = get_metadata_profile_filename(clean_sym, clean_tf, lb, hz, st, win)
    file_path = os.path.join(target_profiles_dir, filename)

    calibrated_at = profile.get('calibrated_at') or profile.get('created_at') or pd.Timestamp.now().strftime('%Y-%m-%dT%H:%M:%S')

    raw_metrics = profile.get('metrics', {})
    raw_factors = profile.get('calibration_factors', {})

    dir_acc = raw_metrics.get('directional_accuracy')
    if dir_acc is None:
        dir_acc_pct = float(raw_metrics.get('directional_accuracy_pct', 0.0))
        dir_acc = round(dir_acc_pct / 100.0, 4)
    else:
        dir_acc = float(dir_acc)

    bias_pct = raw_factors.get('systematic_bias_pct')
    if bias_pct is None:
        bias_pct = raw_metrics.get('systematic_bias_pct', 0.0)
    bias_pct = float(bias_pct)

    k_factor = raw_factors.get('slope_gain_k')
    if k_factor is None:
        k_factor = raw_metrics.get('slope_gain_k', 1.0)
    k_factor = float(k_factor)

    mae = float(raw_metrics.get('mae', 0.0))
    rmse = float(raw_metrics.get('rmse', 0.0))
    mape = float(raw_metrics.get('mape', 0.0))

    profile_payload = {
        "symbol": clean_sym,
        "timeframe": clean_tf,
        "lookback": lb,
        "horizon": hz,
        "step_size": st,
        "max_windows": win,
        "calibrated_at": calibrated_at,
        "metrics": {
            "directional_accuracy": dir_acc,
            "systematic_bias_pct": round(bias_pct, 4),
            "slope_gain_k": round(k_factor, 4),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape": round(mape, 2)
        },
        "calibration_factors": raw_factors,
        "sample_windows": profile.get("sample_windows", [])
    }

    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(profile_payload, f, indent=2, ensure_ascii=False)

    profile.update(profile_payload)

    # Save latest profile alias in data/profiles/
    latest_alias = os.path.join(target_profiles_dir, f"calib_{clean_sym}_{clean_tf}_latest.json")
    try:
        with open(latest_alias, 'w', encoding='utf-8') as f:
            json.dump(profile_payload, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

    # Backward compatibility: also mirror to data/calibration/
    legacy_dir = os.path.join(root_dir, 'data', 'calibration')
    try:
        os.makedirs(legacy_dir, exist_ok=True)
        legacy_path = os.path.join(legacy_dir, get_profile_filename(clean_sym, clean_tf))
        with open(legacy_path, 'w', encoding='utf-8') as f:
            json.dump(profile_payload, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

    return file_path


def find_metadata_profile(
    symbol: str,
    timeframe: str,
    lookback: Optional[int] = None,
    horizon: Optional[int] = None,
    step_size: Optional[int] = None,
    max_windows: Optional[int] = None,
    search_dirs: Optional[List[str]] = None
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Locates matching calibration profile.
    Priority:
      1. Exact match: calib_{symbol}_{timeframe}_L{lookback}_H{horizon}_S{step}_W{windows}.json
      2. Latest matching symbol & timeframe in data/profiles/
      3. Legacy calibration_profile_{symbol}_{timeframe}.json in data/calibration/
    Returns (profile_dict, file_path) or (None, None).
    """
    clean_sym = symbol.strip().upper().replace('/', '_')
    clean_tf = timeframe.strip().upper()
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    profiles_dir = os.path.join(root_dir, 'data', 'profiles')
    legacy_dir = os.path.join(root_dir, 'data', 'calibration')

    if not search_dirs:
        search_dirs = [profiles_dir, legacy_dir]

    # 1. Load latest alias in data/profiles/ if present
    latest_alias = os.path.join(profiles_dir, f"calib_{clean_sym}_{clean_tf}_latest.json")
    latest_profile: Optional[Dict[str, Any]] = None
    if os.path.isfile(latest_alias):
        try:
            with open(latest_alias, 'r', encoding='utf-8') as f:
                latest_profile = json.load(f)
        except Exception:
            latest_profile = None

    # 2. Exact match check if parameters provided
    if lookback and horizon and step_size and max_windows:
        exact_fname = get_metadata_profile_filename(clean_sym, clean_tf, int(lookback), int(horizon), int(step_size), int(max_windows))
        for d in search_dirs:
            exact_path = os.path.join(d, exact_fname)
            if os.path.isfile(exact_path):
                try:
                    with open(exact_path, 'r', encoding='utf-8') as f:
                        exact_profile = json.load(f)
                    # If latest profile is newer than exact profile, prefer latest
                    if latest_profile and str(latest_profile.get("calibrated_at", "")) > str(exact_profile.get("calibrated_at", "")):
                        return latest_profile, latest_alias
                    return exact_profile, exact_path
                except Exception as e:
                    print(f"[Calibration] Warning reading {exact_path}: {e}")

    if latest_profile:
        return latest_profile, latest_alias

    # 3. Search for any profile matching calib_{clean_sym}_{clean_tf}_*.json, pick newest
    if os.path.isdir(profiles_dir):
        matching = []
        prefix = f"calib_{clean_sym}_{clean_tf}_"
        for fname in os.listdir(profiles_dir):
            if fname.startswith(prefix) and fname.endswith('.json'):
                matching.append(os.path.join(profiles_dir, fname))
        if matching:
            matching.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            for m_path in matching:
                try:
                    with open(m_path, 'r', encoding='utf-8') as f:
                        return json.load(f), m_path
                except Exception:
                    continue

    # 4. Check legacy calibration directory
    legacy_path = os.path.join(legacy_dir, get_profile_filename(clean_sym, clean_tf))
    if os.path.isfile(legacy_path):
        try:
            with open(legacy_path, 'r', encoding='utf-8') as f:
                return json.load(f), legacy_path
        except Exception:
            pass

    return None, None


def check_profile_status(
    symbol: str,
    timeframe: str,
    lookback: Optional[int] = None,
    horizon: Optional[int] = None,
    step_size: Optional[int] = None,
    max_windows: Optional[int] = None,
    search_dirs: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Checks if calibration profile exists, computes days_ago and is_outdated.
    Returns standard status dict:
      {
        "exists": bool,
        "calibrated_at": str,
        "days_ago": float,
        "is_outdated": bool,
        "metrics": dict,
        "file_path": str, ...
      }
    """
    profile, file_path = find_metadata_profile(
        symbol=symbol,
        timeframe=timeframe,
        lookback=lookback,
        horizon=horizon,
        step_size=step_size,
        max_windows=max_windows,
        search_dirs=search_dirs
    )

    if profile is None:
        return {
            "exists": False,
            "message": "Chưa từng calibration",
            "symbol": symbol.strip().upper(),
            "timeframe": timeframe.strip().upper()
        }

    calibrated_at = profile.get("calibrated_at") or profile.get("created_at") or ""
    days_ago = 0.0
    try:
        if calibrated_at:
            cal_dt = pd.to_datetime(calibrated_at)
            now_dt = pd.Timestamp.now()
            if hasattr(cal_dt, 'tz') and cal_dt.tz is not None:
                cal_dt = cal_dt.tz_localize(None)
            diff_sec = (now_dt - cal_dt).total_seconds()
            days_ago = max(0.0, round(diff_sec / 86400.0, 2))
    except Exception:
        days_ago = 0.0

    is_outdated = bool(days_ago >= 2.0)

    return {
        "exists": True,
        "calibrated_at": calibrated_at,
        "days_ago": days_ago,
        "is_outdated": is_outdated,
        "metrics": profile.get("metrics", {}),
        "file_path": file_path,
        "symbol": profile.get("symbol", symbol.strip().upper()),
        "timeframe": profile.get("timeframe", timeframe.strip().upper()),
        "lookback": profile.get("lookback", lookback),
        "horizon": profile.get("horizon", horizon),
        "step_size": profile.get("step_size", step_size),
        "max_windows": profile.get("max_windows", max_windows),
        "profile": profile
    }


def load_calibration_profile(
    symbol: str,
    timeframe: str,
    lookback: Optional[int] = None,
    horizon: Optional[int] = None,
    step_size: Optional[int] = None,
    max_windows: Optional[int] = None,
    search_dirs: Optional[List[str]] = None
) -> Optional[Dict[str, Any]]:
    """
    Backward-compatible loader that returns the profile dictionary if found.
    """
    profile, _ = find_metadata_profile(
        symbol=symbol,
        timeframe=timeframe,
        lookback=lookback,
        horizon=horizon,
        step_size=step_size,
        max_windows=max_windows,
        search_dirs=search_dirs
    )
    return profile


