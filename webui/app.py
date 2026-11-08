import os
import pandas as pd
import numpy as np
import json
import plotly.graph_objects as go
import plotly.utils
from flask import Flask, render_template, request, jsonify, g
from flask_cors import CORS
import sys
import warnings
import datetime
import threading
import atexit
import time
import uuid
from typing import Optional, Callable, Dict, Any, Tuple, List
warnings.filterwarnings('ignore')

# Add project root directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from kronos.services.audit_logger import (
        AuditLogger,
        AuditTracer,
        get_audit_logger,
        classify_and_capture_error
    )
except ImportError:
    from webui.audit_logger import (
        AuditLogger,
        AuditTracer,
        get_audit_logger,
        classify_and_capture_error
    )

try:
    from webui.calibration import (
        WalkForwardCalibrator,
        apply_calibration,
        save_calibration_profile,
        load_calibration_profile,
        find_metadata_profile,
        check_profile_status,
        get_metadata_profile_filename
    )
except ImportError:
    from calibration import (
        WalkForwardCalibrator,
        apply_calibration,
        save_calibration_profile,
        load_calibration_profile,
        find_metadata_profile,
        check_profile_status,
        get_metadata_profile_filename
    )

try:
    from kronos.services.calibrate_service import (
        determine_adaptive_calibration_plan,
        is_weekly_timeframe,
        AdaptivePlan,
        release_memory
    )
except ImportError:
    from webui.calibrate_service import (
        determine_adaptive_calibration_plan,
        is_weekly_timeframe,
        AdaptivePlan,
        release_memory
    )

try:
    from webui.data_engine import (
        fetch_candles,
        CandleFetchResult,
        fetch_mt5_candles,
        fetch_yfinance_candles,
        clean_ticker_for_yfinance,
        is_likely_us_stock
    )
except ImportError:
    from data_engine import (
        fetch_candles,
        CandleFetchResult,
        fetch_mt5_candles,
        fetch_yfinance_candles,
        clean_ticker_for_yfinance,
        is_likely_us_stock
    )

try:
    import timesfm
    from huggingface_hub import hf_hub_download

    # TimesFM 2.0 (500M) API wrapper with extended context length (1024)
    class TimesFm:
        def __init__(self, context_len=1024, horizon_len=128, input_patch_len=32, output_patch_len=128, num_layers=50, model_dims=1280, backend="cpu", use_positional_embedding=False, **kwargs):
            self.context_len = context_len
            self.horizon_len = horizon_len
            self.hparams = timesfm.TimesFmHparams(
                context_len=context_len,
                horizon_len=horizon_len,
                input_patch_len=input_patch_len,
                output_patch_len=output_patch_len,
                num_layers=num_layers,
                model_dims=model_dims,
                backend=backend,
                use_positional_embedding=use_positional_embedding
            )
            self.tfm = None

        def load_from_checkpoint(self, repo_id="google/timesfm-2.0-500m-pytorch", **kwargs):
            try:
                ckpt_path = hf_hub_download(repo_id=repo_id, filename="torch_model.ckpt")
                checkpoint = timesfm.TimesFmCheckpoint(path=ckpt_path)
            except Exception as e:
                print(f"[TimesFM] Fallback to huggingface_repo_id: {e}")
                checkpoint = timesfm.TimesFmCheckpoint(huggingface_repo_id=repo_id)
            self.tfm = timesfm.timesfm_torch.TimesFmTorch(hparams=self.hparams, checkpoint=checkpoint)

        def forecast(self, inputs, freq=None, **kwargs):
            if freq is None:
                freq = [0] * len(inputs)
            return self.tfm.forecast(inputs, freq=freq, **kwargs)

    timesfm.TimesFm = TimesFm
    TIMESFM_AVAILABLE = True
except ImportError:
    TIMESFM_AVAILABLE = False
    print("Warning: timesfm cannot be imported")

MODEL_AVAILABLE = TIMESFM_AVAILABLE

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False
    print("Warning: MetaTrader5 library cannot be imported")

# Ensure Python standard streams use UTF-8
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

app = Flask(__name__)
CORS(app)
app.config['JSON_AS_ASCII'] = False
if hasattr(app, 'json'):
    app.json.ensure_ascii = False

@app.before_request
def _before_request_audit():
    req_id = request.headers.get('X-Request-ID') or str(uuid.uuid4())
    g.request_id = req_id
    g.request_start_time = time.time()

@app.after_request
def add_charset(response):
    if response.mimetype in ['application/json', 'text/html']:
        response.headers['Content-Type'] = f"{response.mimetype}; charset=utf-8"
    req_id = getattr(g, 'request_id', None)
    if req_id:
        response.headers['X-Request-ID'] = req_id
    return response

# Global variables to store TimesFM model and data
tfm = None
current_df = None
current_data_file = None

# Thread-safe Auto-Calibration state
calibration_lock = threading.Lock()
calibration_state = {
    'is_running': False,
    'symbol': 'XAUUSD',
    'timeframe': 'H1',
    'progress_pct': 0.0,
    'current_step': 0,
    'total_steps': 0,
    'eta_seconds': 0.0,
    'message': 'Sẵn sàng',
    'profile': None,
    'error': None
}

# Thread-safe persistent MT5 Session Manager
class MT5SessionManager:
    """Thread-safe persistent session manager for MetaTrader 5"""
    _lock = threading.RLock()
    _initialized = False

    @classmethod
    def initialize(cls):
        with cls._lock:
            if not MT5_AVAILABLE:
                return False, "MetaTrader5 library is not installed or available"
            try:
                term_info = mt5.terminal_info()
                if term_info is not None:
                    cls._initialized = True
                    return True, "Connected to MT5"
            except Exception:
                pass
            
            if not mt5.initialize():
                err_code, err_msg = mt5.last_error()
                return False, f"MT5 initialization failed: [{err_code}] {err_msg}"
            cls._initialized = True
            return True, "Connected successfully"

    @classmethod
    def get_terminal(cls):
        with cls._lock:
            if not cls._initialized:
                ok, msg = cls.initialize()
                if not ok:
                    raise RuntimeError(msg)
            return mt5

    @classmethod
    def cleanup(cls):
        with cls._lock:
            if cls._initialized:
                try:
                    mt5.shutdown()
                except Exception:
                    pass
                cls._initialized = False

# Only disconnect MT5 when the entire Flask application process terminates
atexit.register(MT5SessionManager.cleanup)

def classify_mt5_symbol(s):
    """Categorize MT5 SymbolInfo into canonical asset groups"""
    path = getattr(s, 'path', '') or ''
    name = (getattr(s, 'name', '') or '').upper()
    desc = (getattr(s, 'description', '') or '').lower()
    path_lower = path.lower()
    
    if 'metals' in path_lower or name.startswith(('XAU', 'XAG', 'XPT', 'XPD')) or 'gold' in desc or 'silver' in desc:
        return 'Metals'
    if 'crypto' in path_lower or any(c in name for c in ['BTC', 'ETH', 'SOL', 'XRP', 'DOGE', 'BNB', 'LTC']):
        return 'Crypto'
    if 'forex' in path_lower:
        return 'Forex'
    if 'indices' in path_lower or 'index' in path_lower or any(idx in name for idx in ['US30', 'NAS100', 'SPX500', 'GER40', 'UK100', 'JP225', 'HK50', 'USTEC']):
        return 'Indices'
    if 'commodities' in path_lower or 'energies' in path_lower or any(c in name for c in ['OIL', 'BRENT', 'WTI', 'NGAS']):
        return 'Commodities'
    if 'stock' in path_lower or 'shares' in path_lower or 'equities' in path_lower:
        return 'Stocks'
    if 'bond' in path_lower:
        return 'Bonds'
    return 'Other'

def resolve_mt5_symbol(symbol_query):
    """Resolve symbol name handling broker suffixes (.raw, .pro, m, +, c)"""
    if not MT5_AVAILABLE:
        return symbol_query
    sym_u = symbol_query.strip().upper()
    info = mt5.symbol_info(sym_u)
    if info is not None:
        return info.name
    # Common broker suffixes
    suffixes = ['.raw', 'm', '.pro', '+', 'c', '_i', '.ecn']
    for suf in suffixes:
        test_sym = sym_u + suf
        if mt5.symbol_info(test_sym) is not None:
            return test_sym
    clean_sym = sym_u.split('.')[0].replace('+', '').replace('_', '')
    if mt5.symbol_info(clean_sym) is not None:
        return clean_sym
    for suf in suffixes:
        test_sym = clean_sym + suf
        if mt5.symbol_info(test_sym) is not None:
            return test_sym
    return sym_u

# Cached MT5 symbols
_cached_mt5_groups = None
_cached_mt5_time = 0

# MetaTrader 5 timeframe mapping supporting uppercase, lowercase, and numeric formats
TIMEFRAME_MAP = {
    'M1': mt5.TIMEFRAME_M1 if MT5_AVAILABLE else 1,
    'M2': mt5.TIMEFRAME_M2 if MT5_AVAILABLE else 2,
    'M3': mt5.TIMEFRAME_M3 if MT5_AVAILABLE else 3,
    'M4': mt5.TIMEFRAME_M4 if MT5_AVAILABLE else 4,
    'M5': mt5.TIMEFRAME_M5 if MT5_AVAILABLE else 5,
    'M6': mt5.TIMEFRAME_M6 if MT5_AVAILABLE else 6,
    'M10': mt5.TIMEFRAME_M10 if MT5_AVAILABLE else 10,
    'M12': mt5.TIMEFRAME_M12 if MT5_AVAILABLE else 12,
    'M15': mt5.TIMEFRAME_M15 if MT5_AVAILABLE else 15,
    'M20': mt5.TIMEFRAME_M20 if MT5_AVAILABLE else 20,
    'M30': mt5.TIMEFRAME_M30 if MT5_AVAILABLE else 30,
    'H1': mt5.TIMEFRAME_H1 if MT5_AVAILABLE else 16385,
    'H2': mt5.TIMEFRAME_H2 if MT5_AVAILABLE else 16386,
    'H3': mt5.TIMEFRAME_H3 if MT5_AVAILABLE else 16387,
    'H4': mt5.TIMEFRAME_H4 if MT5_AVAILABLE else 16388,
    'H6': mt5.TIMEFRAME_H6 if MT5_AVAILABLE else 16390,
    'H8': mt5.TIMEFRAME_H8 if MT5_AVAILABLE else 16392,
    'H12': mt5.TIMEFRAME_H12 if MT5_AVAILABLE else 16396,
    'D1': mt5.TIMEFRAME_D1 if MT5_AVAILABLE else 16408,
    'W1': mt5.TIMEFRAME_W1 if MT5_AVAILABLE else 32769,
    'MN1': mt5.TIMEFRAME_MN1 if MT5_AVAILABLE else 49153,
}
# Backward compatibility alias
MT5_TIMEFRAMES = TIMEFRAME_MAP

def normalize_timeframe(tf_input: Any) -> Tuple[str, Any]:
    """
    Normalizes timeframe input into canonical uppercase string and MT5 timeframe enum.
    Supports:
      - String representations: 'm15', 'M15', 'h4', 'H4', 'd1', 'D1', '15', '240', etc.
      - Numeric representations: 1, 5, 15, 30, 60, 240, 1440, etc.
    """
    if tf_input is None:
        raw_str = "H1"
    else:
        raw_str = str(tf_input).strip().upper()

    numeric_aliases = {
        "1": "M1", "2": "M2", "3": "M3", "4": "M4", "5": "M5", "6": "M6",
        "10": "M10", "12": "M12", "15": "M15", "20": "M20", "30": "M30",
        "60": "H1", "120": "H2", "180": "H3", "240": "H4", "360": "H6",
        "480": "H8", "720": "H12", "1440": "D1", "10080": "W1", "43200": "MN1"
    }

    canonical_tf = numeric_aliases.get(raw_str, raw_str)
    default_enum = mt5.TIMEFRAME_H1 if MT5_AVAILABLE else 16385
    tf_enum = TIMEFRAME_MAP.get(canonical_tf, default_enum)
    return canonical_tf, tf_enum

# Available model configurations
AVAILABLE_MODELS = {
    'timesfm-2.0-500m': {
        'name': 'Google TimesFM 2.0 (500M - Khuyên dùng)',
        'model_id': 'google/timesfm-2.0-500m-pytorch',
        'context_length': 1024,
        'horizon_length': 128,
        'params': '500M',
        'description': 'Google TimesFM 2.0 (500M - Khuyên dùng)'
    },
    'timesfm-1.0-200m': {
        'name': 'Google TimesFM 1.0 (200M - Legacy)',
        'model_id': 'google/timesfm-1.0-200m-pytorch',
        'context_length': 512,
        'horizon_length': 128,
        'params': '200M',
        'description': 'Google TimesFM 1.0 (200M - Legacy)'
    }
}

def ensure_timesfm_loaded():
    """Ensure TimesFM 2.0 500M instance is loaded and ready for CPU inference"""
    global tfm
    if tfm is None and TIMESFM_AVAILABLE:
        print("[TimesFM] Loading Google TimesFM 2.0 500M checkpoint on CPU (context_len=1024)...")
        tfm = timesfm.TimesFm(
            context_len=1024,
            horizon_len=128,
            input_patch_len=32,
            output_patch_len=128,
            num_layers=50,
            model_dims=1280,
            backend="cpu",
            use_positional_embedding=False
        )
        tfm.load_from_checkpoint(repo_id="google/timesfm-2.0-500m-pytorch")
        print("[TimesFM] Google TimesFM 2.0 500M checkpoint loaded successfully!")
    return tfm

def load_data_files():
    """Scan data directory and return available data files"""
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    data_files = []
    
    if os.path.exists(data_dir):
        for file in os.listdir(data_dir):
            if file.endswith(('.csv', '.feather')):
                file_path = os.path.join(data_dir, file)
                file_size = os.path.getsize(file_path)
                data_files.append({
                    'name': file,
                    'path': file_path,
                    'size': f"{file_size / 1024:.1f} KB" if file_size < 1024*1024 else f"{file_size / (1024*1024):.1f} MB"
                })
    
    return data_files

def load_data_file(file_path):
    """Load data file"""
    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith('.feather'):
            df = pd.read_feather(file_path)
        else:
            return None, "Unsupported file format"
        
        # Check required columns
        required_cols = ['open', 'high', 'low', 'close']
        if not all(col in df.columns for col in required_cols):
            return None, f"Missing required columns: {required_cols}"
        
        # Process timestamp column
        if 'timestamps' in df.columns:
            df['timestamps'] = pd.to_datetime(df['timestamps'])
        elif 'timestamp' in df.columns:
            df['timestamps'] = pd.to_datetime(df['timestamp'])
        elif 'time' in df.columns:
            df['timestamps'] = pd.to_datetime(df['time'])
        elif 'date' in df.columns:
            # If column name is 'date', rename it to 'timestamps'
            df['timestamps'] = pd.to_datetime(df['date'])
        else:
            # If no timestamp column exists, create one
            df['timestamps'] = pd.date_range(start='2024-01-01', periods=len(df), freq='1H')
        
        # Ensure numeric columns are numeric type
        for col in ['open', 'high', 'low', 'close']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Process volume column (optional)
        if 'volume' in df.columns:
            df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
        
        # Process amount column (optional, but not used for prediction)
        if 'amount' in df.columns:
            df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
        
        # Remove rows containing NaN values
        df = df.dropna()
        
        return df, None
        
    except Exception as e:
        return None, f"Failed to load file: {str(e)}"

def save_prediction_results(file_path, prediction_type, prediction_results, actual_data, input_data, prediction_params):
    """Save prediction results to file"""
    try:
        # Create prediction results directory
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prediction_results')
        os.makedirs(results_dir, exist_ok=True)
        
        # Generate filename
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'prediction_{timestamp}.json'
        filepath = os.path.join(results_dir, filename)
        
        # Prepare data for saving
        save_data = {
            'timestamp': datetime.datetime.now().isoformat(),
            'file_path': file_path,
            'prediction_type': prediction_type,
            'prediction_params': prediction_params,
            'input_data_summary': {
                'rows': len(input_data),
                'columns': list(input_data.columns),
                'price_range': {
                    'open': {'min': float(input_data['open'].min()), 'max': float(input_data['open'].max())},
                    'high': {'min': float(input_data['high'].min()), 'max': float(input_data['high'].max())},
                    'low': {'min': float(input_data['low'].min()), 'max': float(input_data['low'].max())},
                    'close': {'min': float(input_data['close'].min()), 'max': float(input_data['close'].max())}
                },
                'last_values': {
                    'open': float(input_data['open'].iloc[-1]),
                    'high': float(input_data['high'].iloc[-1]),
                    'low': float(input_data['low'].iloc[-1]),
                    'close': float(input_data['close'].iloc[-1])
                }
            },
            'prediction_results': prediction_results,
            'actual_data': actual_data,
            'analysis': {}
        }
        
        # If actual data exists, perform comparison analysis
        if actual_data and len(actual_data) > 0:
            # Calculate continuity analysis
            if len(prediction_results) > 0 and len(actual_data) > 0:
                last_pred = prediction_results[0]  # First prediction point
            first_actual = actual_data[0]      # First actual point
                
            save_data['analysis']['continuity'] = {
                    'last_prediction': {
                        'open': last_pred['open'],
                        'high': last_pred['high'],
                        'low': last_pred['low'],
                        'close': last_pred['close']
                    },
                    'first_actual': {
                        'open': first_actual['open'],
                        'high': first_actual['high'],
                        'low': first_actual['low'],
                        'close': first_actual['close']
                    },
                    'gaps': {
                        'open_gap': abs(last_pred['open'] - first_actual['open']),
                        'high_gap': abs(last_pred['high'] - first_actual['high']),
                        'low_gap': abs(last_pred['low'] - first_actual['low']),
                        'close_gap': abs(last_pred['close'] - first_actual['close'])
                    },
                    'gap_percentages': {
                        'open_gap_pct': (abs(last_pred['open'] - first_actual['open']) / first_actual['open']) * 100,
                        'high_gap_pct': (abs(last_pred['high'] - first_actual['high']) / first_actual['high']) * 100,
                        'low_gap_pct': (abs(last_pred['low'] - first_actual['low']) / first_actual['low']) * 100,
                        'close_gap_pct': (abs(last_pred['close'] - first_actual['close']) / first_actual['close']) * 100
                    }
                }
        
        # Save to file
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)
        
        print(f"Prediction results saved to: {filepath}")
        return filepath
        
    except Exception as e:
        print(f"Failed to save prediction results: {e}")
        return None

def sanitize_floats(series_or_list):
    """Sanitize float values, replacing NaN/Inf with None and converting to pure Python float list."""
    clean = []
    if series_or_list is None:
        return clean
    for val in series_or_list:
        try:
            v = float(val)
            if np.isnan(v) or np.isinf(v):
                clean.append(None)
            else:
                clean.append(v)
        except (TypeError, ValueError):
            clean.append(None)
    return clean

def sanitize_timestamps(series_or_list):
    """Sanitize timestamps into clean '%Y-%m-%d %H:%M:%S' strings."""
    clean = []
    if series_or_list is None:
        return clean
    for val in series_or_list:
        try:
            dt = pd.to_datetime(val)
            clean.append(dt.strftime('%Y-%m-%d %H:%M:%S'))
        except Exception:
            clean.append(str(val))
    return clean

def create_prediction_chart(historical_input, pred_df, lookback=400, pred_len=120, actual_df=None, historical_start_idx=0, y_timestamp=None, calibrated_pred_df=None, confidence_bounds=None):
    """
    Create prediction chart with clean, serialized lists.
    Traces:
      - Trace 1 (Lịch sử 400 nến): Candlestick
      - Trace 2 (Thực tế 120 nến đối chiếu): Đường nét đứt màu xanh (dashed blue line)
      - Trace 3 (Dự báo thô 120 nến): Đường nét liền màu cam (solid orange line)
      - Trace 4 (Dự báo sau hiệu chỉnh): Đường nét đứt màu xanh ngọc có marker (dashed cyan line)
      - Trace 5 (Dải tin cậy 90% P05-P95): Vùng bóng mờ mờ
    Layout:
      - xaxis: type='date', autorange=True
      - yaxis: autorange=True, fixedrange=False
    """
    # Determine historical_df
    if isinstance(historical_input, pd.DataFrame):
        if len(historical_input) <= lookback + pred_len and 'timestamps' in historical_input.columns:
            if len(historical_input) == lookback:
                historical_df = historical_input
            else:
                historical_df = historical_input.iloc[:lookback]
        else:
            start_pos = min(historical_start_idx, max(0, len(historical_input) - lookback))
            historical_df = historical_input.iloc[start_pos:start_pos+lookback]
    else:
        historical_df = pd.DataFrame()

    fig = go.Figure()

    # 1. Historical data (Candlestick)
    hist_time_col = 'timestamps' if 'timestamps' in historical_df.columns else ('time' if 'time' in historical_df.columns else None)
    if hist_time_col and len(historical_df) > 0:
        hist_times = sanitize_timestamps(historical_df[hist_time_col])
    else:
        hist_times = [str(i) for i in range(len(historical_df))]

    hist_opens = sanitize_floats(historical_df['open']) if 'open' in historical_df.columns else []
    hist_highs = sanitize_floats(historical_df['high']) if 'high' in historical_df.columns else []
    hist_lows = sanitize_floats(historical_df['low']) if 'low' in historical_df.columns else []
    hist_closes = sanitize_floats(historical_df['close']) if 'close' in historical_df.columns else []

    if len(hist_times) > 0 and len(hist_opens) > 0:
        fig.add_trace(go.Candlestick(
            x=hist_times,
            open=hist_opens,
            high=hist_highs,
            low=hist_lows,
            close=hist_closes,
            name=f'Lịch sử ({len(hist_times)} nến)',
            increasing_line_color='#10b981',
            decreasing_line_color='#ef4444'
        ))

    last_hist_time = hist_times[-1] if len(hist_times) > 0 else None
    last_hist_close = hist_closes[-1] if len(hist_closes) > 0 else None

    # Determine timestamps for future/comparison period
    future_times = []
    if actual_df is not None and len(actual_df) > 0:
        actual_time_col = 'timestamps' if 'timestamps' in actual_df.columns else ('time' if 'time' in actual_df.columns else None)
        if actual_time_col:
            future_times = sanitize_timestamps(actual_df[actual_time_col])

    if not future_times and y_timestamp is not None and len(y_timestamp) > 0:
        future_times = sanitize_timestamps(y_timestamp)

    if not future_times and pred_df is not None and len(pred_df) > 0:
        if isinstance(pred_df.index, (pd.DatetimeIndex, pd.Series)) and len(pred_df.index) > 0:
            try:
                future_times = sanitize_timestamps(pred_df.index)
            except Exception:
                pass
        if not future_times and last_hist_time:
            try:
                last_dt = pd.to_datetime(last_hist_time)
                if len(hist_times) >= 2:
                    step = pd.to_datetime(hist_times[-1]) - pd.to_datetime(hist_times[-2])
                else:
                    step = pd.Timedelta(hours=1)
                future_times = [(last_dt + (i + 1) * step).strftime('%Y-%m-%d %H:%M:%S') for i in range(len(pred_df))]
            except Exception:
                pass

    # 2. Trace 2: Actual comparison data (Đường nét đứt màu xanh)
    if actual_df is not None and len(actual_df) > 0:
        actual_closes = sanitize_floats(actual_df['close']) if 'close' in actual_df.columns else []
        actual_times = future_times[:len(actual_closes)] if len(future_times) >= len(actual_closes) else sanitize_timestamps(actual_df.get('timestamps', actual_df.get('time', [])))
        
        # Connect smoothly with last historical point
        x_actual = ([last_hist_time] if last_hist_time else []) + actual_times
        y_actual = ([last_hist_close] if last_hist_close is not None else []) + actual_closes
        
        fig.add_trace(go.Scatter(
            x=x_actual,
            y=y_actual,
            mode='lines',
            name=f'Thực tế đối chiếu ({len(actual_closes)} nến)',
            line=dict(color='#2563eb', width=2, dash='dash')
        ))

    # 3. Trace 3: Prediction data (Đường nét liền màu đỏ/cam)
    if pred_df is not None and len(pred_df) > 0:
        pred_closes = sanitize_floats(pred_df['close']) if 'close' in pred_df.columns else []
        pred_x_times = future_times[:len(pred_closes)]
        
        # Connect smoothly with last historical point
        x_pred = ([last_hist_time] if last_hist_time else []) + pred_x_times
        y_pred = ([last_hist_close] if last_hist_close is not None else []) + pred_closes
        
        fig.add_trace(go.Scatter(
            x=x_pred,
            y=y_pred,
            mode='lines',
            name=f'Dự báo TimesFM 2.0 ({len(pred_closes)} nến)',
            line=dict(color='#ea580c', width=2.5)
        ))

    # 4. Trace 4: Calibrated Prediction data & Confidence Band
    if calibrated_pred_df is not None and len(calibrated_pred_df) > 0:
        cal_closes = sanitize_floats(calibrated_pred_df['close']) if 'close' in calibrated_pred_df.columns else []
        cal_x_times = future_times[:len(cal_closes)]
        
        # Connect smoothly with last historical point
        x_cal = ([last_hist_time] if last_hist_time else []) + cal_x_times
        y_cal = ([last_hist_close] if last_hist_close is not None else []) + cal_closes
        
        fig.add_trace(go.Scatter(
            x=x_cal,
            y=y_cal,
            mode='lines+markers',
            name=f'Dự báo sau Hiệu chỉnh (Calibrated TimesFM 2.0)',
            line=dict(color='#06b6d4', width=2.5, dash='dash'),
            marker=dict(size=5, symbol='diamond')
        ))

        # Trace 5: Empirical Quantile Confidence Tunnel (P05 - P95)
        if confidence_bounds and 'upper_bound' in confidence_bounds and 'lower_bound' in confidence_bounds:
            up_vals = sanitize_floats(confidence_bounds['upper_bound'])
            low_vals = sanitize_floats(confidence_bounds['lower_bound'])
            if len(up_vals) == len(cal_x_times) and len(low_vals) == len(cal_x_times):
                x_tunnel = cal_x_times + cal_x_times[::-1]
                y_tunnel = up_vals + low_vals[::-1]
                fig.add_trace(go.Scatter(
                    x=x_tunnel,
                    y=y_tunnel,
                    fill='toself',
                    fillcolor='rgba(6, 182, 212, 0.12)',
                    line=dict(color='rgba(255,255,255,0)'),
                    hoverinfo='skip',
                    showlegend=True,
                    name='Dải tin cậy 90% (P05 - P95)'
                ))

    # Calculate default zoom range focusing on last ~70 historical candles + future predictions
    zoom_start = None
    zoom_end = None
    if len(hist_times) > 0:
        focus_idx = max(0, len(hist_times) - 70)
        zoom_start = hist_times[focus_idx]
        zoom_end = future_times[-1] if future_times else hist_times[-1]

    xaxis_dict = dict(
        type='date',
        title='Thời gian',
        rangeslider=dict(visible=True, thickness=0.07),
        showspikes=True,
        spikemode='across',
        spikesnap='cursor',
        spikedash='dot',
        spikethickness=1,
        spikecolor='#64748b'
    )
    if zoom_start and zoom_end:
        xaxis_dict['range'] = [zoom_start, zoom_end]
        xaxis_dict['autorange'] = False
    else:
        xaxis_dict['autorange'] = True

    yaxis_dict = dict(
        autorange=True,
        fixedrange=False,
        title='Giá',
        showspikes=True,
        spikemode='across',
        spikesnap='cursor',
        spikedash='dot',
        spikethickness=1,
        spikecolor='#64748b'
    )

    # Layout configuration
    chart_title = 'Dự báo Tương lai Google TimesFM 2.0 500M (Live Future Forecast)' if (actual_df is None or len(actual_df) == 0) else 'Đối chiếu Dự báo vs Thực tế Google TimesFM 2.0 500M (Backtest Analysis)'
    fig.update_layout(
        title=chart_title,
        xaxis=xaxis_dict,
        yaxis=yaxis_dict,
        template='plotly_white',
        height=750,
        margin=dict(l=60, r=40, t=50, b=40),
        showlegend=True,
        hovermode='x unified',
        dragmode='pan'
    )

    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder, ensure_ascii=False)

def detect_timeframe(df):
    """Detect data time frequency"""
    if len(df) < 2 or 'timestamps' not in df.columns:
        return "Unknown"
    
    time_diffs = []
    for i in range(1, min(10, len(df))):
        diff = df['timestamps'].iloc[i] - df['timestamps'].iloc[i-1]
        time_diffs.append(diff)
    
    if not time_diffs:
        return "Unknown"
    
    avg_diff = sum(time_diffs, pd.Timedelta(0)) / len(time_diffs)
    
    if avg_diff < pd.Timedelta(minutes=1):
        return f"{avg_diff.total_seconds():.0f} seconds"
    elif avg_diff < pd.Timedelta(hours=1):
        return f"{avg_diff.total_seconds() / 60:.0f} minutes"
    elif avg_diff < pd.Timedelta(days=1):
        return f"{avg_diff.total_seconds() / 3600:.0f} hours"
    else:
        return f"{avg_diff.days} days"

def create_candlestick_chart(df, title='K-Line Chart'):
    """Create a candlestick chart for loaded data preview with clean lists"""
    fig = go.Figure()
    
    display_df = df.iloc[-1024:] if len(df) > 1024 else df
    time_col = 'timestamps' if 'timestamps' in display_df.columns else ('time' if 'time' in display_df.columns else None)
    if time_col and len(display_df) > 0:
        x_vals = sanitize_timestamps(display_df[time_col])
    else:
        x_vals = [str(i) for i in range(len(display_df))]
    
    fig.add_trace(go.Candlestick(
        x=x_vals,
        open=sanitize_floats(display_df['open']),
        high=sanitize_floats(display_df['high']),
        low=sanitize_floats(display_df['low']),
        close=sanitize_floats(display_df['close']),
        name=f'Nến dữ liệu ({len(x_vals)} nến)',
        increasing_line_color='#10b981',
        decreasing_line_color='#ef4444'
    ))

    # Focus default view on the last ~80 candles
    zoom_start = x_vals[max(0, len(x_vals) - 80)] if len(x_vals) > 0 else None
    zoom_end = x_vals[-1] if len(x_vals) > 0 else None

    xaxis_dict = dict(
        type='date',
        title='Thời gian',
        rangeslider=dict(visible=True, thickness=0.07),
        showspikes=True,
        spikemode='across',
        spikesnap='cursor',
        spikedash='dot',
        spikethickness=1,
        spikecolor='#64748b'
    )
    if zoom_start and zoom_end:
        xaxis_dict['range'] = [zoom_start, zoom_end]
        xaxis_dict['autorange'] = False
    else:
        xaxis_dict['autorange'] = True

    yaxis_dict = dict(
        autorange=True,
        fixedrange=False,
        title='Giá',
        showspikes=True,
        spikemode='across',
        spikesnap='cursor',
        spikedash='dot',
        spikethickness=1,
        spikecolor='#64748b'
    )
    
    fig.update_layout(
        title=title,
        xaxis=xaxis_dict,
        yaxis=yaxis_dict,
        template='plotly_white',
        height=750,
        margin=dict(l=60, r=40, t=50, b=40),
        showlegend=True,
        hovermode='x unified',
        dragmode='pan'
    )
    
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder, ensure_ascii=False)

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/api/data-files')
def get_data_files():
    """Get available data file list"""
    data_files = load_data_files()
    return jsonify(data_files)

@app.route('/api/load-data', methods=['POST'])
def load_data():
    """Load data file"""
    global current_df, current_data_file
    try:
        data = request.get_json()
        file_path = data.get('file_path')
        
        if not file_path:
            return jsonify({'error': 'File path cannot be empty'}), 400
        
        df, error = load_data_file(file_path)
        if error:
            return jsonify({'error': error}), 400
        
        current_df = df.copy()
        current_data_file = file_path
        
        # Return data information
        data_info = {
            'rows': len(df),
            'columns': list(df.columns),
            'start_date': df['timestamps'].min().isoformat() if 'timestamps' in df.columns else 'N/A',
            'end_date': df['timestamps'].max().isoformat() if 'timestamps' in df.columns else 'N/A',
            'price_range': {
                'min': float(df[['open', 'high', 'low', 'close']].min().min()),
                'max': float(df[['open', 'high', 'low', 'close']].max().max())
            },
            'prediction_columns': ['open', 'high', 'low', 'close'] + (['volume'] if 'volume' in df.columns else []),
            'timeframe': detect_timeframe(df)
        }
        
        chart_json = create_candlestick_chart(df, f'Loaded Data - {os.path.basename(file_path)} ({len(df)} rows)')
        
        return jsonify({
            'success': True,
            'data_info': data_info,
            'chart': chart_json,
            'message': f'Successfully loaded data, total {len(df)} rows'
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to load data: {str(e)}'}), 500

@app.route('/api/mt5/symbols', methods=['GET'])
def get_mt5_symbols():
    """Scan and return available MT5 assets categorized into groups"""
    global _cached_mt5_groups, _cached_mt5_time
    
    if not MT5_AVAILABLE:
        return jsonify({'error': 'MetaTrader5 library is not available.'}), 400
    
    ok, msg = MT5SessionManager.initialize()
    if not ok:
        return jsonify({'error': f'Cannot connect to MT5: {msg}'}), 500
        
    group_filter = request.args.get('group', 'all').strip()
    search_query = request.args.get('search', '').strip().lower()
    force_refresh = request.args.get('refresh', 'false').lower() == 'true'
    
    with MT5SessionManager._lock:
        now = time.time()
        if _cached_mt5_groups is None or force_refresh or (now - _cached_mt5_time > 300):
            symbols = mt5.symbols_get()
            if symbols is None:
                err_code, err_msg = mt5.last_error()
                return jsonify({'error': f'Failed to retrieve MT5 symbols: [{err_code}] {err_msg}'}), 500
            
            groups = {
                'Metals': [],
                'Forex': [],
                'Crypto': [],
                'Indices': [],
                'Commodities': [],
                'Stocks': [],
                'Bonds': [],
                'Other': []
            }
            
            for s in symbols:
                grp = classify_mt5_symbol(s)
                if grp not in groups:
                    groups[grp] = []
                groups[grp].append({
                    'name': s.name,
                    'description': s.description or s.name,
                    'path': s.path or '',
                    'digits': s.digits,
                    'spread': s.spread,
                    'visible': bool(s.visible)
                })
            
            # Prioritize popular and visible symbols
            priority_symbols = ['XAUUSD', 'EURUSD', 'GBPUSD', 'BTCUSD', 'ETHUSD', 'US30', 'NAS100', 'SPX500']
            for grp in groups:
                groups[grp].sort(key=lambda item: (
                    0 if item['name'] in priority_symbols else (1 if item['visible'] else 2),
                    item['name']
                ))
            
            _cached_mt5_groups = groups
            _cached_mt5_time = now

    # Filter by group and search if requested
    filtered_groups = {}
    for grp, sym_list in _cached_mt5_groups.items():
        if group_filter != 'all' and grp.lower() != group_filter.lower():
            continue
        if search_query:
            matched = [s for s in sym_list if search_query in s['name'].lower() or search_query in s['description'].lower()]
        else:
            matched = sym_list
        if matched or (group_filter != 'all' and group_filter.lower() == grp.lower()):
            filtered_groups[grp] = matched

    category_counts = {grp: len(sym_list) for grp, sym_list in _cached_mt5_groups.items()}

    return jsonify({
        'success': True,
        'groups': filtered_groups,
        'category_counts': category_counts,
        'total_groups': len(filtered_groups),
        'message': f'Successfully retrieved symbols for {len(filtered_groups)} categories'
    })

def fetch_mt5_candles_unified(
    symbol: str,
    timeframe: Any,
    count: int = 1500
) -> Tuple[Optional[pd.DataFrame], Optional[str], Optional[str]]:
    """
    Unified MT5 candlestick data fetching engine used across WebUI, API, and Calibration.
    
    Performs:
      1. MT5 connection initialization via persistent MT5SessionManager.
      2. Symbol name resolution (accounting for broker suffixes like .raw, m, .pro).
      3. Symbol activation via mt5.symbol_select(symbol, True).
      4. Timeframe normalization to MT5 enum.
      5. Safe copy_rates_from_pos with retry logic.
      6. DataFrame normalization to standard columns: ['time', 'open', 'high', 'low', 'close', 'tick_volume', 'volume'].
      7. DateTime parsing, ascending sort, and drop duplicates/nulls.
      8. Local CSV cache saving in data/ folder.

    Returns:
      (df, resolved_symbol, error_message)
    """
    if not MT5_AVAILABLE:
        return None, None, "MetaTrader5 library is not installed or available."

    ok, msg = MT5SessionManager.initialize()
    if not ok:
        return None, None, f"Failed to initialize MetaTrader 5: {msg}"

    canonical_tf, tf_enum = normalize_timeframe(timeframe)
    resolved_symbol = resolve_mt5_symbol(symbol)
    needed_count = max(1, int(count))

    with MT5SessionManager._lock:
        # 1. Warm-up / select symbol in Market Watch
        mt5.symbol_select(resolved_symbol, True)

        # 2. Fetch rates from position 0
        rates = mt5.copy_rates_from_pos(resolved_symbol, tf_enum, 0, needed_count)
        if rates is None or len(rates) < needed_count:
            for _ in range(2):
                time.sleep(0.5)
                new_rates = mt5.copy_rates_from_pos(resolved_symbol, tf_enum, 0, needed_count)
                if new_rates is not None:
                    rates = new_rates
                    if len(rates) >= needed_count:
                        break

    if rates is None or len(rates) == 0:
        err_code, err_msg = mt5.last_error() if MT5_AVAILABLE else (0, "Unknown")
        return None, resolved_symbol, f"Không thể lấy nến từ MT5 cho {resolved_symbol} ({canonical_tf}): [{err_code}] {err_msg}"

    # 3. Convert to pandas DataFrame with standard columns: ['time', 'open', 'high', 'low', 'close', 'tick_volume']
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')

    if 'tick_volume' in df.columns:
        df['volume'] = df['tick_volume']
    elif 'real_volume' in df.columns:
        df['volume'] = df['real_volume']
    else:
        df['volume'] = 0

    if 'tick_volume' not in df.columns:
        df['tick_volume'] = df['volume']

    # Ensure numeric columns
    for col in ['open', 'high', 'low', 'close', 'volume', 'tick_volume']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['open', 'high', 'low', 'close'])
    df = df.sort_values('time').drop_duplicates(subset=['time']).reset_index(drop=True)
    df['timestamps'] = df['time']

    # 4. Save local CSV copy for caching
    try:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
        os.makedirs(data_dir, exist_ok=True)
        csv_path = os.path.join(data_dir, f"{resolved_symbol}_{canonical_tf}_{len(df)}.csv")
        df[['time', 'open', 'high', 'low', 'close', 'volume']].to_csv(csv_path, index=False)
    except Exception:
        pass

    return df, resolved_symbol, None


@app.route('/api/mt5/fetch_candles', methods=['POST'])
@app.route('/api/fetch_mt5', methods=['POST'])
def fetch_mt5():
    """Fetch live candlestick data from MetaTrader 5 with adaptive history fetching and retry"""
    global current_df, current_data_file
    
    try:
        data = request.get_json(force=True, silent=True) or {}
        raw_symbol = str(data.get('symbol', 'XAUUSD')).strip() or 'XAUUSD'
        raw_tf = data.get('timeframe', data.get('tf', 'H1'))
        canonical_tf, _ = normalize_timeframe(raw_tf)
        count = int(data.get('count', 1500))
        if count <= 0:
            count = 1500

        df, resolved_symbol, error_msg = fetch_mt5_candles_unified(raw_symbol, canonical_tf, count)
        if df is None:
            # Fallback to dual-source fetch_candles (yfinance for US equities / real data)
            cand_res = fetch_candles(raw_symbol, canonical_tf, count)
            if cand_res.df is not None and len(cand_res.df) >= 32:
                df = cand_res.df
                resolved_symbol = cand_res.symbol
                error_msg = None
            else:
                return jsonify({'error': error_msg or f"Không thể lấy nến cho {raw_symbol}"}), 400

        actual_count = len(df)
        if actual_count < 520:
            return jsonify({
                'error': f"Tài sản {resolved_symbol} ở khung {canonical_tf} chỉ có {actual_count} nến hợp lệ sau xử lý, không đủ mức tối thiểu 520 nến để dự báo."
            }), 400

        warning_msg = None
        if actual_count < count:
            warning_msg = f"Yêu cầu {count} nến, broker chỉ cung cấp tối đa {actual_count} nến mới nhất."

        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
        csv_filename = f"{resolved_symbol}_{canonical_tf}_{actual_count}.csv"
        csv_path = os.path.join(data_dir, csv_filename)

        current_df = df.copy()
        current_data_file = csv_path
        latest_close = float(df['close'].iloc[-1])

        data_info = {
            'rows': actual_count,
            'columns': list(df.columns),
            'start_date': df['timestamps'].min().isoformat(),
            'end_date': df['timestamps'].max().isoformat(),
            'price_range': {
                'min': float(df[['open', 'high', 'low', 'close']].min().min()),
                'max': float(df[['open', 'high', 'low', 'close']].max().max())
            },
            'prediction_columns': ['open', 'high', 'low', 'close', 'volume'],
            'timeframe': canonical_tf
        }

        chart_json = create_candlestick_chart(df, f'{resolved_symbol} ({canonical_tf}) - Latest {actual_count} Candles (MT5 Live)')

        msg_text = f"Đã nạp thành công {actual_count} nến cho {resolved_symbol} ({canonical_tf}) từ MT5. Giá đóng cửa mới nhất: {latest_close:.4f}"
        if warning_msg:
            msg_text = f"{warning_msg} {msg_text}"

        return jsonify({
            'success': True,
            'warning': warning_msg,
            'message': msg_text,
            'symbol': raw_symbol,
            'resolved_symbol': resolved_symbol,
            'timeframe': canonical_tf,
            'requested_count': count,
            'count': actual_count,
            'actual_count': actual_count,
            'latest_close': latest_close,
            'file_path': csv_path,
            'file_name': csv_filename,
            'data_info': data_info,
            'chart': chart_json
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Lỗi nạp nến MT5: {str(e)}'}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """Perform prediction (Live Future Forecast or Backtest Comparison)"""
    global tfm
    try:
        data = request.get_json()
        file_path = data.get('file_path')
        mode = str(data.get('mode', data.get('forecast_mode', 'live'))).lower()
        if mode not in ['live', 'backtest']:
            mode = 'live'
        
        # Get prediction quality parameters
        temperature = float(data.get('temperature', 1.0))
        top_p = float(data.get('top_p', 0.9))
        sample_count = int(data.get('sample_count', 1))
        
        if not file_path:
            return jsonify({'error': 'File path cannot be empty'}), 400
        
        # Lookback and predict_length
        lookback = int(data.get('lookback', 1024))
        lookback = max(32, min(1024, lookback))
        
        predict_length = int(data.get('predict_length') or data.get('pred_len', 10))
        predict_length = max(5, min(128, predict_length))
        
        # Load data
        df, error = load_data_file(file_path)
        if error:
            return jsonify({'error': error}), 400
        
        if len(df) < lookback:
            return jsonify({'error': f'Dữ liệu chỉ có {len(df)} nến, cần tối thiểu {lookback} nến'}), 400
        
        # Ensure TimesFM model is loaded
        if tfm is None:
            if not TIMESFM_AVAILABLE:
                return jsonify({'error': 'TimesFM model library not available'}), 400
            ensure_timesfm_loaded()
        
        # Slicing based on Mode (Live vs Backtest)
        if mode == 'live':
            # LIVE FORECAST: Always take the newest `lookback` candles up to the current end
            historical_df = df.iloc[-lookback:].copy()
            actual_df = None
        else:
            # BACKTEST: Slice historical window and reserve subsequent candles as ground truth
            start_date = data.get('start_date')
            if start_date:
                start_dt = pd.to_datetime(start_date)
                mask = df['timestamps'] >= start_dt
                time_range_df = df[mask]
                
                if len(time_range_df) >= lookback + predict_length:
                    historical_df = time_range_df.iloc[:lookback].copy()
                    actual_df = time_range_df.iloc[lookback:lookback+predict_length].copy()
                else:
                    if len(df) >= lookback + predict_length:
                        historical_df = df.iloc[-(lookback + predict_length):-predict_length].copy()
                        actual_df = df.iloc[-predict_length:].copy()
                    else:
                        historical_df = df.iloc[-lookback:].copy()
                        actual_df = None
            else:
                if len(df) >= lookback + predict_length:
                    historical_df = df.iloc[-(lookback + predict_length):-predict_length].copy()
                    actual_df = df.iloc[-predict_length:].copy()
                else:
                    historical_df = df.iloc[-lookback:].copy()
                    actual_df = None
        
        # Prepare inputs for TimesFM (slice up to 1024 points)
        raw_closes = historical_df['close'].values.astype(np.float32)
        last_val = float(raw_closes[-1]) if len(raw_closes) > 0 else 1.0

        # Ratio-scaling relative to last close to prevent mean-reversion drift
        if last_val > 0 and np.all(raw_closes > 0):
            scaled_input = raw_closes / last_val
            point_forecast, _ = tfm.forecast(
                [scaled_input],
                freq=[0]
            )
            predicted_closes = (point_forecast[0][:predict_length] * last_val).tolist()
        else:
            point_forecast, _ = tfm.forecast(
                [raw_closes],
                freq=[0]
            )
            predicted_closes = point_forecast[0][:predict_length].tolist()
        
        # Extract history data
        hist_time_col = 'timestamps' if 'timestamps' in historical_df.columns else ('time' if 'time' in historical_df.columns else None)
        history_times = sanitize_timestamps(historical_df[hist_time_col]) if hist_time_col else [str(i) for i in range(len(historical_df))]
        history_closes = sanitize_floats(historical_df['close'])
        
        # Generate predicted timestamps based on MT5 timeframe
        if actual_df is not None and len(actual_df) == predict_length:
            predicted_times = sanitize_timestamps(actual_df['timestamps'])
        else:
            last_ts = pd.to_datetime(historical_df['timestamps'].iloc[-1])
            if len(historical_df) >= 5:
                diffs = historical_df['timestamps'].diff().dropna()
                step = diffs.iloc[-5:].median()
                if pd.isnull(step) or step <= pd.Timedelta(0):
                    step = pd.Timedelta(hours=1)
            elif len(historical_df) >= 2:
                step = pd.to_datetime(historical_df['timestamps'].iloc[-1]) - pd.to_datetime(historical_df['timestamps'].iloc[-2])
            else:
                step = pd.Timedelta(hours=1)
            
            # Check if dataset contains weekends (crypto trades 24/7, metals/forex trade Mon-Fri)
            is_crypto_or_weekend = False
            if 'timestamps' in historical_df.columns:
                is_crypto_or_weekend = bool(historical_df['timestamps'].dt.weekday.isin([5, 6]).any())
            
            predicted_times = []
            curr = last_ts
            for _ in range(predict_length):
                curr = curr + step
                if step >= pd.Timedelta(days=1) and not is_crypto_or_weekend:
                    while curr.weekday() in (5, 6): # Skip Sat & Sun
                        curr = curr + pd.Timedelta(days=1)
                predicted_times.append(curr.strftime('%Y-%m-%d %H:%M:%S'))
        
        # Baseline price (last known close)
        baseline_price = float(historical_df['close'].iloc[-1])
        
        # Prepare prediction_results
        prediction_results = []
        for i, pred_c in enumerate(predicted_closes):
            ts = predicted_times[i] if i < len(predicted_times) else f"T+{i+1}"
            prev_c = predicted_closes[i-1] if i > 0 else baseline_price
            step_change = pred_c - prev_c
            step_change_pct = (step_change / prev_c * 100) if prev_c != 0 else 0.0
            cum_change = pred_c - baseline_price
            cum_change_pct = (cum_change / baseline_price * 100) if baseline_price != 0 else 0.0
            
            prediction_results.append({
                'step': i + 1,
                'timestamp': ts,
                'open': float(pred_c),
                'high': float(pred_c),
                'low': float(pred_c),
                'close': float(pred_c),
                'prev_close': float(prev_c),
                'step_change': float(step_change),
                'step_change_pct': float(step_change_pct),
                'cum_change': float(cum_change),
                'cum_change_pct': float(cum_change_pct),
                'volume': 0.0,
                'amount': 0.0
            })
        
        # Prepare actual data for comparison (if exists in backtest mode)
        actual_data = []
        if actual_df is not None and len(actual_df) > 0:
            for i, (_, row) in enumerate(actual_df.iterrows()):
                ts = pd.to_datetime(row['timestamps']).strftime('%Y-%m-%d %H:%M:%S') if ('timestamps' in row and pd.notnull(row['timestamps'])) else str(row.get('time', ''))
                act_c = float(row['close']) if pd.notnull(row.get('close')) else 0.0
                pred_c = float(predicted_closes[i]) if i < len(predicted_closes) else 0.0
                diff = pred_c - act_c
                diff_pct = (diff / act_c * 100) if act_c != 0 else 0.0
                actual_data.append({
                    'step': i + 1,
                    'timestamp': ts,
                    'open': float(row['open']) if pd.notnull(row.get('open')) else 0.0,
                    'high': float(row['high']) if pd.notnull(row.get('high')) else 0.0,
                    'low': float(row['low']) if pd.notnull(row.get('low')) else 0.0,
                    'close': act_c,
                    'actual_close': act_c,
                    'predicted_close': pred_c,
                    'diff': diff,
                    'diff_pct': diff_pct,
                    'volume': float(row['volume']) if 'volume' in row and pd.notnull(row['volume']) else 0.0,
                    'amount': float(row['amount']) if 'amount' in row and pd.notnull(row['amount']) else 0.0
                })
        
        # Overall trend summary
        terminal_price = float(predicted_closes[-1])
        total_change = terminal_price - baseline_price
        total_change_pct = (total_change / baseline_price * 100) if baseline_price != 0 else 0.0
        
        if total_change_pct > 0.3:
            trend_signal = "BULLISH"
            trend_label = "DỰ BÁO TĂNG TRƯỞNG (BULLISH)"
            trend_color = "#10b981"
        elif total_change_pct < -0.3:
            trend_signal = "BEARISH"
            trend_label = "DỰ BÁO SUY GIẢM (BEARISH)"
            trend_color = "#ef4444"
        else:
            trend_signal = "NEUTRAL"
            trend_label = "ĐI NGANG (NEUTRAL / SIDEWAYS)"
            trend_color = "#f59e0b"

        last_hist_time_str = str(historical_df['timestamps'].iloc[-1]) if 'timestamps' in historical_df.columns else ''
        summary = {
            'mode': mode,
            'baseline_price': baseline_price,
            'terminal_price': terminal_price,
            'total_change': total_change,
            'total_change_pct': total_change_pct,
            'trend_signal': trend_signal,
            'trend_label': trend_label,
            'trend_color': trend_color,
            'last_historical_time': last_hist_time_str,
            'first_forecast_time': predicted_times[0] if len(predicted_times) > 0 else '',
            'last_forecast_time': predicted_times[-1] if len(predicted_times) > 0 else '',
            'horizon': predict_length,
            'lookback': len(historical_df)
        }
        
        # Auto-Calibration application
        use_calibration = bool(data.get('use_calibration', True))
        calibrated_closes = None
        calibrated_predictions = None
        confidence_bounds = None
        cal_profile = None

        # Resolve symbol and timeframe
        req_sym = str(data.get('symbol', '')).strip().upper()
        req_tf = str(data.get('timeframe', '')).strip().upper()
        if not req_sym and current_data_file:
            fname = os.path.basename(current_data_file)
            parts = fname.split('_')
            if len(parts) >= 2:
                req_sym = parts[0].upper()
                req_tf = parts[1].upper()
        if not req_sym:
            req_sym = 'XAUUSD'
        if not req_tf:
            req_tf = 'H1'

        if use_calibration:
            cal_profile = load_calibration_profile(req_sym, req_tf, lookback=lookback, horizon=predict_length)
            if cal_profile:
                cal_res = apply_calibration(predicted_closes, baseline_price, cal_profile)
                calibrated_closes = cal_res['calibrated']
                confidence_bounds = {
                    'upper_bound': cal_res['upper_bound'],
                    'lower_bound': cal_res['lower_bound']
                }
                calibrated_predictions = []
                for i, c_c in enumerate(calibrated_closes):
                    ts = predicted_times[i] if i < len(predicted_times) else f"T+{i+1}"
                    calibrated_predictions.append({
                        'step': i + 1,
                        'timestamp': ts,
                        'close': float(c_c),
                        'raw_close': float(predicted_closes[i]),
                        'bias_applied_pts': float(cal_res['bias_applied_pts']),
                        'gain_k': float(cal_res['gain_k_applied'])
                    })

                cal_terminal = float(calibrated_closes[-1])
                cal_change = cal_terminal - baseline_price
                cal_change_pct = (cal_change / baseline_price * 100) if baseline_price != 0 else 0.0

                summary['is_calibrated'] = True
                summary['calibrated_terminal_price'] = cal_terminal
                summary['calibrated_total_change'] = cal_change
                summary['calibrated_total_change_pct'] = cal_change_pct
                summary['calibration_info'] = {
                    'bias_pct': cal_profile.get('calibration_factors', {}).get('systematic_bias_pct', cal_profile.get('metrics', {}).get('systematic_bias_pct', 0.0)),
                    'slope_gain_k': cal_profile.get('calibration_factors', {}).get('slope_gain_k', cal_profile.get('metrics', {}).get('slope_gain_k', 1.0)),
                    'directional_accuracy_pct': cal_profile.get('metrics', {}).get(
                        'directional_accuracy_pct',
                        round(float(cal_profile.get('metrics', {}).get('directional_accuracy', 0.0)) * 100, 2)
                    ),
                    'bias_applied_pts': cal_res.get('bias_applied_pts', 0.0)
                }

        pred_df = pd.DataFrame({'close': predicted_closes})
        calibrated_pred_df = pd.DataFrame({'close': calibrated_closes}) if calibrated_closes else None
        
        # Create chart with sanitized data
        chart_json = create_prediction_chart(
            historical_input=historical_df,
            pred_df=pred_df,
            lookback=lookback,
            pred_len=predict_length,
            actual_df=actual_df,
            calibrated_pred_df=calibrated_pred_df,
            confidence_bounds=confidence_bounds
        )
        
        has_comparison = (mode == 'backtest' and actual_df is not None and len(actual_data) > 0)
        prediction_type = f"Google TimesFM 2.0 (500M) Live Forecast ({len(historical_df)} history, {predict_length} future)" if mode == 'live' else f"Google TimesFM 2.0 (500M) Backtest ({len(historical_df)} history, {predict_length} actual)"
        
        return jsonify({
            'status': 'success',
            'success': True,
            'mode': mode,
            'prediction_type': prediction_type,
            'history_times': history_times,
            'history_closes': history_closes,
            'predicted_times': predicted_times,
            'predicted_closes': predicted_closes,
            'calibrated_predictions': calibrated_predictions,
            'is_calibrated': bool(calibrated_closes),
            'chart': chart_json,
            'prediction_results': prediction_results,
            'actual_data': actual_data,
            'has_comparison': has_comparison,
            'summary': summary,
            'message': f"Dự báo TimesFM 2.0 thành công {predict_length} nến tiếp theo ({'Live Tương lai' if mode == 'live' else 'Đối chiếu Backtest'})"
        })
        
    except Exception as e:
        return jsonify({'error': f'TimesFM prediction failed: {str(e)}'}), 500
    finally:
        release_memory()

@app.route('/api/load-model', methods=['POST'])
def load_model():
    """Load Google TimesFM model"""
    global tfm
    try:
        if not TIMESFM_AVAILABLE:
            return jsonify({'error': 'TimesFM library not available'}), 400
        
        data = request.get_json() or {}
        model_key = data.get('model_key', 'timesfm-2.0-500m')
        device = 'cpu'
        
        if '1.0-200m' in model_key:
            tfm = timesfm.TimesFm(
                context_len=512,
                horizon_len=128,
                input_patch_len=32,
                output_patch_len=128,
                num_layers=20,
                model_dims=1280,
                backend="cpu"
            )
            tfm.load_from_checkpoint(repo_id="google/timesfm-1.0-200m-pytorch")
            active_key = 'timesfm-1.0-200m'
        else:
            ensure_timesfm_loaded()
            active_key = 'timesfm-2.0-500m'
            
        model_config = AVAILABLE_MODELS.get(model_key, AVAILABLE_MODELS.get(active_key, list(AVAILABLE_MODELS.values())[0]))
        
        return jsonify({
            'success': True,
            'message': f'Model loaded successfully: {model_config["name"]} on {device}',
            'model_info': {
                'name': model_config['name'],
                'params': model_config['params'],
                'context_length': model_config['context_length'],
                'description': model_config['description']
            }
        })
    except Exception as e:
        return jsonify({'error': f'Model loading failed: {str(e)}'}), 500

@app.route('/api/available-models')
def get_available_models():
    """Get available model list"""
    return jsonify({
        'models': AVAILABLE_MODELS,
        'model_available': TIMESFM_AVAILABLE
    })

@app.route('/api/model-status')
def get_model_status():
    """Get TimesFM model status"""
    if TIMESFM_AVAILABLE:
        if tfm is not None:
            active_name = 'Google TimesFM 2.0 (500M - Khuyên dùng)' if getattr(tfm, 'context_len', 1024) == 1024 else 'Google TimesFM 1.0 (200M - Legacy)'
            return jsonify({
                'available': True,
                'loaded': True,
                'message': f'{active_name} loaded and available',
                'current_model': {
                    'name': active_name,
                    'device': 'cpu'
                }
            })
        else:
            return jsonify({
                'available': True,
                'loaded': False,
                'message': 'Google TimesFM model available but not loaded'
            })
    else:
        return jsonify({
            'available': False,
            'loaded': False,
            'message': 'TimesFM model library not available, please install related dependencies'
        })

def get_calibration_dataframe(
    symbol: str,
    timeframe: Any,
    lookback: int,
    horizon: int,
    step_size: int,
    max_windows: int,
    file_path: Optional[str] = None
) -> Tuple[Optional[pd.DataFrame], str, Optional[str]]:
    """
    Unified candlestick loader for Calibration Engine.
    Priority 1: Explicit file_path
    Priority 2: Unified MT5 fetch
    Priority 3: Local CSV cache
    """
    canonical_tf, _ = normalize_timeframe(timeframe)
    resolved_sym = resolve_mt5_symbol(symbol) if MT5_AVAILABLE else symbol.strip().upper()
    needed_candles = int(lookback) + (int(max_windows) * int(step_size)) + int(horizon)
    min_required = int(lookback) + int(horizon)

    # Priority 1: explicitly passed file_path
    if file_path and os.path.isfile(file_path):
        loaded_df, _ = load_data_file(file_path)
        if loaded_df is not None:
            loaded_df.attrs['source'] = 'file'
            if len(loaded_df) >= min_required:
                return loaded_df, resolved_sym, None
            else:
                return loaded_df, resolved_sym, f"Số nến không đủ mức tối thiểu. Cần ít nhất {min_required} nến (lookback {lookback} + horizon {horizon}), hiện có {len(loaded_df)} nến."

    # Priority 2: Dual-source engine (MT5 broker + yfinance real data fallback)
    cand_res = fetch_candles(symbol, canonical_tf, needed_candles)
    if cand_res.df is not None:
        cand_res.df.attrs['source'] = cand_res.source
        actual_sym = cand_res.symbol or resolved_sym
        if len(cand_res.df) >= min_required:
            return cand_res.df, actual_sym, None
        else:
            return cand_res.df, actual_sym, f"Số nến không đủ mức tối thiểu. Cần ít nhất {min_required} nến (lookback {lookback} + horizon {horizon}), hiện có {len(cand_res.df)} nến."

    # Priority 3: Fallback to largest local data file
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    if os.path.exists(data_dir):
        clean_s = clean_ticker_for_yfinance(symbol)
        candidates = [
            os.path.join(data_dir, f) for f in os.listdir(data_dir)
            if (f.upper().startswith(f"{symbol.upper()}_{canonical_tf.upper()}_") or
                f.upper().startswith(f"{clean_s.upper()}_{canonical_tf.upper()}_") or
                f.upper().startswith(f"{resolved_sym.upper()}_{canonical_tf.upper()}_")) and f.endswith('.csv')
        ]
        if candidates:
            candidates.sort(key=lambda p: os.path.getsize(p), reverse=True)
            for cand_path in candidates:
                cand_df, _ = load_data_file(cand_path)
                if cand_df is not None:
                    cand_df.attrs['source'] = 'cache'
                    if len(cand_df) >= min_required:
                        return cand_df, resolved_sym, None
                    else:
                        return cand_df, resolved_sym, f"Số nến không đủ mức tối thiểu. Cần ít nhất {min_required} nến (lookback {lookback} + horizon {horizon}), hiện có {len(cand_df)} nến."

    return None, resolved_sym, f"Không thể lấy dữ liệu nến cho {symbol}"


def execute_calibration_with_df(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    lookback: int,
    horizon: int,
    step_size: int,
    actual_windows: int,
    progress_callback: Optional[Callable] = None,
    tracer: Optional[Any] = None
) -> Tuple[Dict[str, Any], str]:
    """
    Executes Walk-Forward Calibration using an already loaded/fetched DataFrame,
    utilizing TimesFM 2.0 batched inference for high performance.
    """
    global tfm
    clean_sym = symbol.strip().upper()
    clean_tf = timeframe.strip().upper()
    lb = int(lookback)
    hz = int(horizon)
    st = int(step_size)
    win_cnt = int(actual_windows)

    if tfm is None:
        ensure_timesfm_loaded()

    # Batched predictor for TimesFM 2.0 (500M)
    def timesfm_batch_predictor(hist_list: List[np.ndarray], h_len: int) -> List[np.ndarray]:
        scaled_inputs = []
        last_prices = []
        for hist in hist_list:
            last_p = float(hist[-1])
            last_prices.append(last_p)
            if last_p > 0 and np.all(hist > 0):
                scaled_inputs.append(hist / last_p)
            else:
                scaled_inputs.append(hist)

        preds, _ = tfm.forecast(scaled_inputs, freq=[0] * len(scaled_inputs))
        results = []
        for i, p in enumerate(preds):
            last_p = last_prices[i]
            if last_p > 0 and np.all(hist_list[i] > 0):
                results.append(p[:h_len] * last_p)
            else:
                results.append(p[:h_len])
        return results

    calibrator = WalkForwardCalibrator(
        df=df,
        lookback_len=lb,
        horizon_len=hz,
        step_size=st,
        max_windows=win_cnt
    )

    try:
        profile = calibrator.run(
            batch_predictor_fn=timesfm_batch_predictor,
            batch_size=10,
            progress_callback=progress_callback,
            tracer=tracer
        )
        saved_file = save_calibration_profile(profile, clean_sym, clean_tf, lb, hz, st, win_cnt)
        profile['file_path'] = saved_file
        return profile, saved_file
    finally:
        release_memory()


def execute_calibration(
    symbol: str,
    timeframe: str,
    lookback: int = 1024,
    horizon: int = 10,
    step_size: int = 20,
    max_windows: Optional[int] = 50,
    file_path: Optional[str] = None,
    progress_callback: Optional[Callable] = None
) -> Tuple[Dict[str, Any], str]:
    """
    High-level entry point for Walk-Forward Calibration.
    Resolves data via unified pipeline and delegates to execute_calibration_with_df.
    """
    canonical_tf, _ = normalize_timeframe(timeframe)
    win_cnt = int(max_windows) if max_windows and int(max_windows) > 0 else 50
    lb = int(lookback)
    hz = int(horizon)
    st = int(step_size)

    df, resolved_sym, err_msg = get_calibration_dataframe(
        symbol=symbol,
        timeframe=canonical_tf,
        lookback=lb,
        horizon=hz,
        step_size=st,
        max_windows=win_cnt,
        file_path=file_path
    )
    if df is None:
        raise ValueError(err_msg or f"Không đủ dữ liệu cho {symbol} ({canonical_tf})")

    total_len = len(df)
    min_req = lb + hz
    if total_len < min_req:
        raise ValueError(f"Không đủ dữ liệu cho {symbol} ({canonical_tf}). Cần tối thiểu {min_req} nến, hiện có {total_len}.")

    needed = lb + (win_cnt * st) + hz
    if total_len < needed:
        actual_win = max(1, (total_len - min_req) // st)
    else:
        actual_win = win_cnt

    return execute_calibration_with_df(
        df=df,
        symbol=resolved_sym,
        timeframe=canonical_tf,
        lookback=lb,
        horizon=hz,
        step_size=st,
        actual_windows=actual_win,
        progress_callback=progress_callback
    )


def _run_calibration_thread_with_df(df, symbol, timeframe, lookback, horizon, step_size, actual_windows, tracer=None):
    global calibration_state
    try:
        def progress_cb(cur, total, pct, eta, msg):
            with calibration_lock:
                calibration_state['current_step'] = cur
                calibration_state['total_steps'] = total
                calibration_state['progress_pct'] = round(pct, 1)
                calibration_state['eta_seconds'] = round(eta, 1)
                calibration_state['message'] = msg

        profile, saved_file = execute_calibration_with_df(
            df=df,
            symbol=symbol,
            timeframe=timeframe,
            lookback=lookback,
            horizon=horizon,
            step_size=step_size,
            actual_windows=actual_windows,
            progress_callback=progress_cb,
            tracer=tracer
        )

        with calibration_lock:
            calibration_state['is_running'] = False
            calibration_state['progress_pct'] = 100.0
            calibration_state['eta_seconds'] = 0.0
            calibration_state['profile'] = profile
            calibration_state['message'] = f"Hoàn tất hiệu chỉnh! Directional Acc: {profile['metrics'].get('directional_accuracy_pct', 0)}%, Bias: {profile['metrics'].get('systematic_bias_pct', 0)}%, k: {profile['metrics'].get('slope_gain_k', 1.0)}x"
            calibration_state['error'] = None

        if tracer:
            tracer.finish(status_code=200, summary={
                "symbol": symbol,
                "timeframe": timeframe,
                "actual_windows": actual_windows,
                "file_path": saved_file
            })

    except Exception as e:
        import traceback
        traceback.print_exc()
        if tracer:
            tracer.record_error(exc=e, local_vars=locals(), status_code=500)
        with calibration_lock:
            calibration_state['is_running'] = False
            calibration_state['error'] = str(e)
            calibration_state['message'] = f"Lỗi hiệu chỉnh: {str(e)}"
    finally:
        release_memory()


@app.route('/api/calibrate/check', methods=['POST'])
def check_calibration():
    """
    Check if a calibration profile exists for the given parameters,
    and compute days_ago and is_outdated (true if days_ago >= 2).
    """
    try:
        data = request.get_json(force=True, silent=True) or {}
        symbol = str(data.get('symbol', 'XAUUSD')).strip().upper()
        raw_tf = data.get('timeframe', data.get('tf', 'H1'))
        canonical_tf, _ = normalize_timeframe(raw_tf)
        lookback = int(data.get('lookback', 1024))
        horizon = int(data.get('horizon', 10))
        step_size = int(data.get('step_size', 20))
        max_windows = data.get('max_windows')
        if max_windows is not None:
            try:
                max_windows = int(max_windows)
            except (ValueError, TypeError):
                max_windows = 50
        else:
            max_windows = 50

        status = check_profile_status(
            symbol=symbol,
            timeframe=canonical_tf,
            lookback=lookback,
            horizon=horizon,
            step_size=step_size,
            max_windows=max_windows
        )

        if not status.get("exists", False):
            return jsonify({
                "exists": False,
                "message": "Chưa từng calibration",
                "symbol": symbol,
                "timeframe": canonical_tf
            })

        return jsonify({
            "exists": True,
            "calibrated_at": status["calibrated_at"],
            "days_ago": status["days_ago"],
            "is_outdated": status["is_outdated"],
            "metrics": status["metrics"],
            "file_path": status.get("file_path"),
            "symbol": status["symbol"],
            "timeframe": status["timeframe"]
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            "status": "error",
            "message": f"Check calibration failed: {str(e)}"
        }), 500


@app.route('/api/calibrate/run', methods=['POST'])
def run_calibration():
    """
    Start Walk-Forward Auto-Calibration.
    Supports asynchronous execution (background thread for WebUI polling when async=true)
    AND synchronous headless execution (default, or when sync=true/wait=true for Telegram Bot / TradingAgents).
    """
    global calibration_state
    req_id = getattr(g, 'request_id', None) or str(uuid.uuid4())
    tracer = AuditTracer(endpoint="/api/calibrate/run", request_id=req_id)
    try:
        data = request.get_json(force=True, silent=True) or {}
        
        # 1. Normalize parameters (support 'symbol', 'timeframe', 'tf', etc.)
        raw_sym = str(data.get('symbol', 'XAUUSD')).strip().upper() or 'XAUUSD'
        raw_tf = data.get('timeframe', data.get('tf', 'H1'))
        canonical_tf, _ = normalize_timeframe(raw_tf)
        
        lookback = int(data.get('lookback', 1024))
        horizon = int(data.get('horizon', 10))
        step_size = int(data.get('step_size', 20))
        
        raw_max_win = data.get('max_windows')
        if raw_max_win is not None:
            try:
                max_windows = int(raw_max_win)
                if max_windows <= 0:
                    max_windows = 50
            except (ValueError, TypeError):
                max_windows = 50
        else:
            max_windows = 50
            
        file_path = data.get('file_path')
        is_async = bool(data.get('async', False))
        is_sync = bool(data.get('sync', False) or data.get('wait', False) or not is_async)

        tracer.set_params(
            symbol=raw_sym,
            timeframe=canonical_tf,
            lookback=lookback,
            horizon=horizon,
            step_size=step_size,
            max_windows=max_windows,
            is_sync=is_sync,
            is_async=is_async
        )

        # 2. Fetch data via unified pipeline
        df, resolved_sym, err_msg = get_calibration_dataframe(
            symbol=raw_sym,
            timeframe=canonical_tf,
            lookback=lookback,
            horizon=horizon,
            step_size=step_size,
            max_windows=max_windows,
            file_path=file_path
        )
        
        data_source = getattr(df, 'attrs', {}).get('source', 'none') if df is not None else 'none'
        min_required = lookback + horizon
        tracer.record_data_fetch(df=df, source=data_source, min_required=min_required)

        if df is None:
            diag = tracer.record_error(
                exc=err_msg or f"Không thể lấy dữ liệu nến cho {raw_sym}",
                error_code="DATA_NOT_FOUND",
                reason=err_msg or f"Không thể lấy dữ liệu nến cho {raw_sym}",
                suggestion="Kiểm tra lại ký hiệu mã giao dịch trên MT5 (hoặc broker) và kết nối mạng.",
                status_code=422,
                local_vars=locals()
            )
            return jsonify({
                "status": "error",
                "message": err_msg or f"Không thể lấy dữ liệu nến cho {raw_sym}",
                "error_code": diag["error_code"],
                "reason": diag["reason"],
                "suggestion": diag["suggestion"],
                "request_id": tracer.request_id
            }), 422
            
        total_candles = len(df)
        
        # 3-Tier Data Adaptation Planning
        adaptive_plan = determine_adaptive_calibration_plan(
            symbol=resolved_sym,
            timeframe=canonical_tf,
            n_bars=total_candles,
            lookback=lookback,
            windows=max_windows,
            step=step_size,
            horizon=horizon
        )

        # KỊCH BẢN 3: DỮ LIỆU QUÁ ÍT (N < 150 nến đối với W1)
        if adaptive_plan.scenario == 3 and not adaptive_plan.is_executable:
            tracer.finish(status_code=200, summary={
                "status": "INSUFFICIENT_DATA",
                "actual_bars": total_candles,
                "min_required": 150,
                "recommendation": adaptive_plan.recommendation
            })
            return jsonify({
                "status": "INSUFFICIENT_DATA",
                "actual_bars": total_candles,
                "min_required": 150,
                "recommendation": adaptive_plan.recommendation,
                "request_id": tracer.request_id
            }), 200

        # Nếu không đủ nến tối thiểu cho cấu hình (ví dụ H1 < lookback + horizon)
        if not adaptive_plan.is_executable or total_candles < (adaptive_plan.lookback + horizon):
            msg = f"Số nến không đủ mức tối thiểu. Cần ít nhất {min_required} nến (lookback {lookback} + horizon {horizon}), hiện có {total_candles} nến."
            diag = tracer.record_error(
                exc=msg,
                error_code="INSUFFICIENT_DATA",
                reason=msg,
                suggestion="Tăng số lượng nến nạp hoặc giảm lookback/horizon để phù hợp với số nến hiện có.",
                status_code=400,
                local_vars=locals()
            )
            return jsonify({
                "status": "error",
                "message": msg,
                "error_code": diag["error_code"],
                "reason": diag["reason"],
                "suggestion": diag["suggestion"],
                "request_id": tracer.request_id
            }), 400

        actual_lookback = adaptive_plan.lookback
        actual_windows = adaptive_plan.windows
        actual_step = adaptive_plan.step

        if is_sync:
            # Headless Synchronous Execution
            profile, saved_file = execute_calibration_with_df(
                df=df,
                symbol=resolved_sym,
                timeframe=canonical_tf,
                lookback=actual_lookback,
                horizon=horizon,
                step_size=actual_step,
                actual_windows=actual_windows,
                tracer=tracer
            )
            
            # Update global state so status endpoint reflects completion
            with calibration_lock:
                calibration_state['is_running'] = False
                calibration_state['symbol'] = resolved_sym
                calibration_state['timeframe'] = canonical_tf
                calibration_state['progress_pct'] = 100.0
                calibration_state['profile'] = profile
                calibration_state['message'] = f"Hoàn tất hiệu chỉnh {resolved_sym} ({canonical_tf})"
                calibration_state['error'] = None

            tracer.finish(status_code=200, summary={
                "symbol": resolved_sym,
                "timeframe": canonical_tf,
                "actual_windows": actual_windows,
                "file_path": saved_file
            })

            resp_status = "ADAPTED_SUCCESS" if adaptive_plan.scenario == 2 else "success"
            resp_data = {
                'status': resp_status,
                'success': True,
                'adaptive_mode': adaptive_plan.adaptive_mode,
                'message': f"Walk-Forward Calibration hoàn tất cho {resolved_sym} ({canonical_tf})" + (f" - {adaptive_plan.note}" if adaptive_plan.note else ""),
                'symbol': resolved_sym,
                'timeframe': canonical_tf,
                'actual_windows': actual_windows,
                'lookback': actual_lookback,
                'step_size': actual_step,
                'file_path': saved_file,
                'profile': profile,
                'partial_calibration': profile.get('partial_calibration', False),
                'request_id': tracer.request_id
            }
            if adaptive_plan.note:
                resp_data['note'] = adaptive_plan.note

            return jsonify(resp_data), 200

        # Asynchronous Execution for WebUI
        with calibration_lock:
            if calibration_state['is_running']:
                diag = tracer.record_error(
                    exc="Tiến trình Walk-Forward Calibration đang chạy. Vui lòng đợi hoàn tất.",
                    error_code="CALIBRATION_BUSY",
                    reason="Tiến trình Walk-Forward Calibration đang chạy. Vui lòng đợi hoàn tất.",
                    suggestion="Đợi tiến trình hiện tại hoàn tất trước khi kích hoạt lần chạy mới.",
                    status_code=409,
                    local_vars=locals()
                )
                return jsonify({
                    'status': 'busy',
                    'success': False,
                    'message': 'Tiến trình Walk-Forward Calibration đang chạy. Vui lòng đợi hoàn tất.',
                    'error_code': diag["error_code"],
                    'reason': diag["reason"],
                    'suggestion': diag["suggestion"],
                    'request_id': tracer.request_id
                }), 409

            calibration_state['is_running'] = True
            calibration_state['symbol'] = resolved_sym
            calibration_state['timeframe'] = canonical_tf
            calibration_state['progress_pct'] = 0.0
            calibration_state['current_step'] = 0
            calibration_state['total_steps'] = 0
            calibration_state['eta_seconds'] = 0.0
            calibration_state['message'] = f"Khởi tạo Walk-Forward Calibration ({resolved_sym} {canonical_tf})..."
            calibration_state['profile'] = None
            calibration_state['error'] = None

        worker_thread = threading.Thread(
            target=_run_calibration_thread_with_df,
            args=(df, resolved_sym, canonical_tf, actual_lookback, horizon, actual_step, actual_windows, tracer),
            daemon=True
        )
        worker_thread.start()

        tracer.finish(status_code=200, summary={
            "symbol": resolved_sym,
            "timeframe": canonical_tf,
            "actual_windows": actual_windows,
            "mode": "async_started"
        })

        resp_status = "ADAPTED_STARTED" if adaptive_plan.scenario == 2 else "started"
        resp_data = {
            'status': resp_status,
            'success': True,
            'adaptive_mode': adaptive_plan.adaptive_mode,
            'message': f"Đã bắt đầu tiến trình Walk-Forward Calibration cho {resolved_sym} ({canonical_tf})" + (f" - {adaptive_plan.note}" if adaptive_plan.note else ""),
            'symbol': resolved_sym,
            'timeframe': canonical_tf,
            'actual_windows': actual_windows,
            'lookback': actual_lookback,
            'step_size': actual_step,
            'request_id': tracer.request_id
        }
        if adaptive_plan.note:
            resp_data['note'] = adaptive_plan.note

        return jsonify(resp_data), 200

    except Exception as e:
        import traceback
        traceback.print_exc()
        diag = tracer.record_error(
            exc=e,
            local_vars=locals(),
            status_code=500
        )
        return jsonify({
            "status": "error",
            "message": f"Calibration failed: {str(e)}",
            "error_code": diag["error_code"],
            "reason": diag["reason"],
            "suggestion": diag["suggestion"],
            "request_id": tracer.request_id
        }), 500
    finally:
        release_memory()


@app.route('/api/calibrate/status', methods=['GET'])
def get_calibration_status():
    """Get current calibration job status and progress"""
    with calibration_lock:
        state_copy = dict(calibration_state)
    return jsonify(state_copy)


@app.route('/api/calibrate/profile', methods=['GET'])
def get_calibration_profile():
    """Get saved calibration profile for a symbol and timeframe"""
    symbol = request.args.get('symbol', 'XAUUSD').strip().upper()
    timeframe = request.args.get('timeframe', 'H1').strip().upper()
    lookback = request.args.get('lookback')
    horizon = request.args.get('horizon')
    step_size = request.args.get('step_size')
    max_windows = request.args.get('max_windows')

    lb = int(lookback) if lookback else None
    hz = int(horizon) if horizon else None
    st = int(step_size) if step_size else None
    win = int(max_windows) if max_windows else None

    profile, file_path = find_metadata_profile(symbol, timeframe, lb, hz, st, win)
    if profile:
        return jsonify({
            'success': True,
            'found': True,
            'symbol': symbol,
            'timeframe': timeframe,
            'file_path': file_path,
            'profile': profile
        })
    else:
        return jsonify({
            'success': True,
            'found': False,
            'symbol': symbol,
            'timeframe': timeframe,
            'message': f'Chưa có profile calibration cho {symbol} ({timeframe})'
        })

@app.route('/api/forecast/signal', methods=['POST'])
def forecast_signal():
    """
    Quantitative trading signal generation endpoint based on Google TimesFM 2.0.
    Built for external AI Trading Agents and automated decision services.
    """
    global tfm
    req_id = getattr(g, 'request_id', None) or str(uuid.uuid4())
    tracer = AuditTracer(endpoint="/api/forecast/signal", request_id=req_id)
    try:
        data = request.get_json(force=True, silent=True) or {}
        raw_symbol = str(data.get('symbol', 'XAUUSD')).strip().upper() or 'XAUUSD'
        raw_tf = data.get('timeframe', data.get('tf', 'H1'))
        canonical_tf, tf_enum = normalize_timeframe(raw_tf)
        lookback = int(data.get('lookback', 512))
        lookback = max(32, min(1024, lookback))
        horizon = int(data.get('horizon', 10))
        horizon = max(1, min(128, horizon))

        tracer.set_params(
            symbol=raw_symbol,
            timeframe=canonical_tf,
            lookback=lookback,
            horizon=horizon
        )
        
        # 1. Fetch live candles using dual-source engine (MT5 + yfinance fallback)
        res = fetch_candles(raw_symbol, canonical_tf, n_bars=max(lookback, 100))
        df = res.df
        resolved_sym = res.symbol
        source = res.source

        tracer.record_data_fetch(df=df, source=source, min_required=32)

        digits = 2 if ('XAU' in raw_symbol or 'BTC' in raw_symbol or 'JPY' in raw_symbol or source == 'yfinance') else 4
        if source == 'mt5' and MT5_AVAILABLE:
            try:
                sym_info = mt5.symbol_info(resolved_sym)
                if sym_info:
                    digits = sym_info.digits
            except Exception:
                pass

        # Fallback to local data cache if MT5 copy_rates failed or unavailable
        if df is None or len(df) < 32:
            data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
            clean_s = clean_ticker_for_yfinance(raw_symbol)
            candidate_files = [
                os.path.join(data_dir, f"{raw_symbol}_{canonical_tf}_latest.csv"),
                os.path.join(data_dir, f"{raw_symbol}_{canonical_tf}_1024.csv"),
                os.path.join(data_dir, f"{clean_s}_{canonical_tf}_latest.csv"),
                os.path.join(data_dir, f"{clean_s}_{canonical_tf}_1024.csv"),
                os.path.join(data_dir, f"{raw_symbol}_{canonical_tf}_520.csv"),
                os.path.join(data_dir, f"{resolved_sym}_{canonical_tf}_latest.csv"),
                os.path.join(data_dir, f"{raw_symbol}_H1_latest.csv"),
                os.path.join(data_dir, f"{raw_symbol}_H4_latest.csv"),
            ]
            for c_path in candidate_files:
                if os.path.exists(c_path):
                    loaded_df, _ = load_data_file(c_path)
                    if loaded_df is not None and len(loaded_df) >= 32:
                        df = loaded_df
                        source = 'cache'
                        tracer.record_data_fetch(df=df, source=source, min_required=32)
                        break

        if df is None or len(df) < 32:
            msg = f'Không thể lấy dữ liệu nến cho {raw_symbol} khung {canonical_tf} (cần tối thiểu 32 nến)'
            diag = tracer.record_error(
                exc=msg,
                error_code="DATA_NOT_FOUND",
                reason=msg,
                suggestion="Kiểm tra lại ký hiệu mã giao dịch trên MT5 (hoặc broker) và kết nối mạng.",
                status_code=422,
                local_vars=locals()
            )
            return jsonify({
                'status': 'error',
                'error': msg,
                'message': msg,
                'error_code': diag["error_code"],
                'reason': diag["reason"],
                'suggestion': diag["suggestion"],
                'request_id': tracer.request_id
            }), 422

        symbol = resolved_sym
        timeframe_str = canonical_tf
        
        # 2. Prepare inputs and run TimesFM 2.0 inference
        if tfm is None:
            if not TIMESFM_AVAILABLE:
                diag = tracer.record_error(
                    exc="TimesFM model library not available",
                    error_code="MODEL_NOT_AVAILABLE",
                    reason="TimesFM model library not available",
                    suggestion="Cài đặt thư viện timesfm và tải checkpoint PyTorch phù hợp.",
                    status_code=500,
                    local_vars=locals()
                )
                return jsonify({
                    'status': 'error',
                    'error': 'TimesFM model library not available',
                    'message': 'TimesFM model library not available',
                    'error_code': diag["error_code"],
                    'reason': diag["reason"],
                    'suggestion': diag["suggestion"],
                    'request_id': tracer.request_id
                }), 500
            ensure_timesfm_loaded()
            
        used_lookback = min(lookback, len(df))
        closes = df['close'].values.astype(np.float32)[-used_lookback:]
        current_price = float(closes[-1])
        
        # Normalize relative to latest price level to preserve trend momentum
        if current_price > 0 and np.all(closes > 0):
            scaled_input = closes / current_price
            point_forecast, _ = tfm.forecast([scaled_input], freq=[0])
            projected_closes = (point_forecast[0][:horizon] * current_price).tolist()
        else:
            point_forecast, _ = tfm.forecast([closes], freq=[0])
            projected_closes = point_forecast[0][:horizon].tolist()
            
        # Check for Auto-Calibration profile
        use_calibration = bool(data.get('use_calibration', True))
        if use_calibration:
            cal_status = check_profile_status(
                symbol=symbol,
                timeframe=timeframe_str,
                lookback=lookback,
                horizon=horizon
            )
            if cal_status.get("exists") and cal_status.get("profile"):
                cal_profile = cal_status["profile"]
                cal_res = apply_calibration(projected_closes, current_price, cal_profile)
                proj_arr = np.array(cal_res['calibrated'], dtype=np.float64)

                metrics = cal_status.get('metrics', {})
                factors = cal_profile.get('calibration_factors', {})
                sys_bias = metrics.get('systematic_bias_pct', factors.get('systematic_bias_pct', 0.0))
                slope_k = metrics.get('slope_gain_k', factors.get('slope_gain_k', 1.0))
                dir_acc = metrics.get('directional_accuracy')
                if dir_acc is None:
                    dir_acc = round(float(metrics.get('directional_accuracy_pct', 0.0)) / 100.0, 4)

                prof_file = os.path.basename(cal_status['file_path']) if cal_status.get('file_path') else None
                calibration_meta = {
                    'applied': True,
                    'profile_file': prof_file,
                    'calibrated_at': cal_status.get('calibrated_at'),
                    'days_ago': cal_status.get('days_ago'),
                    'is_outdated': cal_status.get('is_outdated', False),
                    'systematic_bias_pct': round(float(sys_bias), 4),
                    'slope_gain_k': round(float(slope_k), 4),
                    'directional_accuracy': round(float(dir_acc), 4),
                    'bias_applied_pts': round(float(cal_res.get('bias_applied_pts', 0.0)), digits),
                    'raw_terminal_price': round(float(projected_closes[-1]), digits),
                    'calibrated_terminal_price': round(float(proj_arr[-1]), digits)
                }
            else:
                calibration_meta = {
                    'applied': False,
                    'message': 'Chưa từng calibration'
                }
                proj_arr = np.array(projected_closes, dtype=np.float64)
        else:
            calibration_meta = {
                'applied': False,
                'message': 'Disabled'
            }
            proj_arr = np.array(projected_closes, dtype=np.float64)
        
        # 3. Quantitative metrics computation
        # Linear regression slope (% per bar) over the forecast horizon
        t = np.arange(1, horizon + 1, dtype=np.float64)
        y = (proj_arr - current_price) / current_price * 100.0  # % return relative to current price
        
        if horizon > 1:
            t_mean, y_mean = np.mean(t), np.mean(y)
            slope_pct_per_bar = float(np.sum((t - t_mean) * (y - y_mean)) / np.sum((t - t_mean)**2))
            residuals = y - (y_mean + slope_pct_per_bar * (t - t_mean))
            residual_std = float(np.std(residuals))
        else:
            slope_pct_per_bar = float(y[0])
            residual_std = 0.02
            
        # Recent historical volatility (standard deviation of return % per bar)
        hist_returns = np.diff(closes) / closes[:-1] * 100.0
        hist_vol_pct = float(np.std(hist_returns)) if len(hist_returns) > 1 else 0.05
        
        # Uncertainty sigma (%): blend of forecast trajectory residual and market volatility
        uncertainty_sigma_pct = max(residual_std, hist_vol_pct / np.sqrt(max(1, horizon)), 0.02)
        
        # Signal to Noise Ratio (SNR)
        snr = float(abs(slope_pct_per_bar) / uncertainty_sigma_pct) if uncertainty_sigma_pct > 1e-6 else 0.0
        
        # 4. Action determination
        # Threshold: SNR >= 1.2 and |S| >= 0.05%
        if snr >= 1.2 and abs(slope_pct_per_bar) >= 0.05:
            if slope_pct_per_bar > 0:
                action = "STRONG_BUY" if (snr >= 2.0 and slope_pct_per_bar >= 0.10) else "BUY"
            else:
                action = "STRONG_SELL" if (snr >= 2.0 and abs(slope_pct_per_bar) >= 0.10) else "SELL"
        else:
            action = "HOLD"
            
        # Confidence score
        if snr >= 2.0 and abs(slope_pct_per_bar) >= 0.05:
            confidence = "HIGH"
        elif snr >= 1.2:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"
            
        # 5. Execution levels (SL, TP, Target, RRR)
        target_price = float(proj_arr[-1])
        delta_tp = abs(target_price - current_price)
        min_delta = max(0.0005 * current_price, (uncertainty_sigma_pct / 100.0) * current_price * 1.5)
        delta_tp = max(delta_tp, min_delta)
        
        # Target Risk Reward Ratio ~ 1.4
        rrr = 1.4
        delta_sl = delta_tp / rrr
        
        if "BUY" in action:
            suggested_tp = current_price + delta_tp
            suggested_sl = current_price - delta_sl
        elif "SELL" in action:
            suggested_tp = current_price - delta_tp
            suggested_sl = current_price + delta_sl
        else:
            suggested_tp = current_price + delta_tp
            suggested_sl = current_price - delta_sl
            
        actual_rrr = round(abs(suggested_tp - current_price) / max(1e-6, abs(current_price - suggested_sl)), 2)

        tracer.finish(status_code=200, summary={
            'symbol': symbol,
            'timeframe': timeframe_str,
            'action': action,
            'slope_pct_per_bar': round(slope_pct_per_bar, 4),
            'snr': round(snr, 2)
        })
        
        return jsonify({
            'status': 'success',
            'symbol': symbol,
            'timeframe': timeframe_str,
            'current_price': round(current_price, digits),
            'action': action,
            'confidence': confidence,
            'projected_closes': [round(float(p), digits) for p in projected_closes],
            'metrics': {
                'slope_pct_per_bar': round(slope_pct_per_bar, 4),
                'snr': round(snr, 2),
                'uncertainty_sigma_pct': round(uncertainty_sigma_pct, 4),
                'horizon_bars': horizon
            },
            'execution_levels': {
                'target_price': round(target_price, digits),
                'suggested_sl': round(suggested_sl, digits),
                'suggested_tp': round(suggested_tp, digits),
                'risk_reward_ratio': actual_rrr
            },
            'calibration': calibration_meta,
            'request_id': tracer.request_id
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        diag = tracer.record_error(
            exc=e,
            local_vars=locals(),
            status_code=500
        )
        return jsonify({
            'status': 'error',
            'error': f'Forecast signal failed: {str(e)}',
            'message': f'Forecast signal failed: {str(e)}',
            'error_code': diag["error_code"],
            'reason': diag["reason"],
            'suggestion': diag["suggestion"],
            'request_id': tracer.request_id
        }), 500
    finally:
        release_memory()

if __name__ == '__main__':
    print("Starting TimesFM Web UI...")
    print(f"Model availability: {TIMESFM_AVAILABLE}")
    if TIMESFM_AVAILABLE:
        # Pre-load TimesFM model when reloader is ready or in single-process mode
        if os.environ.get("WERKZEUG_RUN_MAIN") == "true" or not app.debug:
            try:
                ensure_timesfm_loaded()
            except Exception as e:
                print(f"Initial model loading error: {e}")
        else:
            print("Tip: You can load Google TimesFM model through /api/load-model endpoint")
    else:
        print("Tip: Please install timesfm package")
    
    app.run(debug=True, host='0.0.0.0', port=7070)
