"""
Dual-Source Market Data Engine for Kronos.
Combines MetaTrader 5 (MT5) broker connectivity with Yahoo Finance (yfinance) real market data fallback,
ensuring high-availability candlestick data for Forex, Commodities, Indices, and US Equities (CFDs).
"""

import os
import re
import time
import threading
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple, NamedTuple, Any, List
import pandas as pd
import numpy as np

# Optional dependencies
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    mt5 = None
    MT5_AVAILABLE = False

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    yf = None
    YFINANCE_AVAILABLE = False


class CandleFetchResult(NamedTuple):
    """Normalized result returned by fetch_candles."""
    df: Optional[pd.DataFrame]
    symbol: str
    source: str  # 'mt5' | 'yfinance' | 'cache' | 'none'


# Standard MT5 Timeframe Map
TIMEFRAME_MAP = {
    "M1": getattr(mt5, "TIMEFRAME_M1", 1) if mt5 else 1,
    "M2": getattr(mt5, "TIMEFRAME_M2", 2) if mt5 else 2,
    "M3": getattr(mt5, "TIMEFRAME_M3", 3) if mt5 else 3,
    "M4": getattr(mt5, "TIMEFRAME_M4", 4) if mt5 else 4,
    "M5": getattr(mt5, "TIMEFRAME_M5", 5) if mt5 else 5,
    "M6": getattr(mt5, "TIMEFRAME_M6", 6) if mt5 else 6,
    "M10": getattr(mt5, "TIMEFRAME_M10", 10) if mt5 else 10,
    "M12": getattr(mt5, "TIMEFRAME_M12", 12) if mt5 else 12,
    "M15": getattr(mt5, "TIMEFRAME_M15", 15) if mt5 else 15,
    "M20": getattr(mt5, "TIMEFRAME_M20", 20) if mt5 else 20,
    "M30": getattr(mt5, "TIMEFRAME_M30", 30) if mt5 else 30,
    "H1": getattr(mt5, "TIMEFRAME_H1", 16385) if mt5 else 16385,
    "H2": getattr(mt5, "TIMEFRAME_H2", 16386) if mt5 else 16386,
    "H3": getattr(mt5, "TIMEFRAME_H3", 16387) if mt5 else 16387,
    "H4": getattr(mt5, "TIMEFRAME_H4", 16388) if mt5 else 16388,
    "H6": getattr(mt5, "TIMEFRAME_H6", 16390) if mt5 else 16390,
    "H8": getattr(mt5, "TIMEFRAME_H8", 16392) if mt5 else 16392,
    "H12": getattr(mt5, "TIMEFRAME_H12", 16396) if mt5 else 16396,
    "D1": getattr(mt5, "TIMEFRAME_D1", 16408) if mt5 else 16408,
    "W1": getattr(mt5, "TIMEFRAME_W1", 32769) if mt5 else 32769,
    "MN1": getattr(mt5, "TIMEFRAME_MN1", 49153) if mt5 else 49153,
}

# Mapping canonical timeframes to Yahoo Finance intervals
TIMEFRAME_TO_YFINANCE = {
    "M1": "1m",
    "M2": "2m",
    "M5": "5m",
    "M15": "15m",
    "M30": "30m",
    "H1": "1h",
    "H2": "1h",
    "H3": "1h",
    "H4": "4h",
    "H6": "1d",
    "H8": "1d",
    "H12": "1d",
    "D1": "1d",
    "W1": "1wk",
    "MN1": "1mo",
}

# Popular US Stock tickers for heuristic matching
COMMON_US_STOCKS = {
    'AAPL', 'MSFT', 'NVDA', 'TSLA', 'AMZN', 'GOOG', 'GOOGL', 'META', 'NFLX',
    'AMD', 'INTC', 'BABA', 'SPY', 'QQQ', 'JNJ', 'JPM', 'V', 'PG', 'UNH',
    'HD', 'MA', 'DIS', 'PYPL', 'BAC', 'XOM', 'CSCO', 'ADBE', 'CRM', 'KO',
    'PEP', 'WMT', 'BA', 'GE', 'UBER', 'COIN', 'PLTR', 'ARM', 'AVGO', 'QCOM',
    'ORCL', 'IBM', 'MU', 'SHOP', 'SQ', 'SNOW', 'CRWD', 'PANW', 'NET', 'DDOG'
}

# Lock for MT5 terminal interactions
_mt5_lock = threading.RLock()
_mt5_initialized = False


def normalize_timeframe(tf_input: Any) -> Tuple[str, Any]:
    """
    Normalizes timeframe input into canonical uppercase string and MT5 timeframe enum.
    Supports string aliases ('m15', 'h4', '1h', '1d') and numeric values (15, 60, 240, 1440).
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

    # Handle standard '1H', '4H', '1D', '15M' formats
    if raw_str.endswith('H') and raw_str[:-1].isdigit():
        raw_str = f"H{raw_str[:-1]}"
    elif raw_str.endswith('M') and raw_str[:-1].isdigit():
        raw_str = f"M{raw_str[:-1]}"
    elif raw_str.endswith('D') and raw_str[:-1].isdigit():
        raw_str = f"D{raw_str[:-1]}"

    canonical_tf = numeric_aliases.get(raw_str, raw_str)
    default_enum = TIMEFRAME_MAP.get("H1", 16385)
    tf_enum = TIMEFRAME_MAP.get(canonical_tf, default_enum)
    return canonical_tf, tf_enum


def is_likely_us_stock(symbol: str) -> bool:
    """
    Checks if a symbol query represents a US Equity / CFD stock.
    Examples: AAPL, #AAPL, AAPL.us, NVDA, TSLA, MSFT.
    """
    s = symbol.strip().upper()
    if s.startswith('#'):
        return True
    if s.endswith(('.US', '.USA')):
        return True
    
    clean = re.sub(r'[^A-Z]', '', s)
    if clean in COMMON_US_STOCKS:
        return True

    # Forex, Metals, Crypto indicators
    is_fx = any(curr in clean for curr in ['EUR', 'USD', 'GBP', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD']) and len(clean) == 6
    is_metal = clean.startswith(('XAU', 'XAG', 'XPT', 'XPD'))
    is_crypto = any(c in clean for c in ['BTC', 'ETH', 'SOL', 'XRP', 'DOGE', 'BNB'])
    
    if is_fx or is_metal or is_crypto:
        return False
        
    # Standard US tickers are 1 to 5 letters
    if 1 <= len(clean) <= 5 and clean.isalpha():
        return True
        
    return False


def clean_ticker_for_yfinance(symbol: str) -> str:
    """
    Cleans broker-specific symbol formatting into standard Yahoo Finance ticker symbol.
    Examples:
      #AAPL -> AAPL
      AAPL.us -> AAPL
      NVDA_i -> NVDA
      MSFTm -> MSFT
      BRK.B -> BRK-B
    """
    s = symbol.strip()
    if s.startswith('#'):
        s = s[1:]
    
    # Strip broker suffixes
    suffixes = ['.us', '.US', '.raw', '.RAW', '.pro', '.PRO', '_i', '_I', 'm', '+', 'c', '.ecn', '.std']
    for suf in suffixes:
        if s.endswith(suf):
            s = s[:-len(suf)]
            break

    # Standard dot notation to hyphen for Yahoo (e.g. BRK.B -> BRK-B)
    if '.' in s:
        s = s.replace('.', '-')

    s_clean = s.upper()
    if s_clean in ("XAUUSD", "GOLD"):
        return "GC=F"
    if s_clean in ("XAGUSD", "SILVER"):
        return "SI=F"
    if s_clean in ("BTCUSD", "BTCUSDT"):
        return "BTC-USD"
    if s_clean in ("ETHUSD", "ETHUSDT"):
        return "ETH-USD"
    if len(s_clean) == 6 and any(s_clean.endswith(fx) or s_clean.startswith(fx) for fx in ("USD", "JPY", "GBP", "EUR", "AUD", "CAD", "CHF", "NZD")):
        return f"{s_clean}=X"

    return s_clean


def get_yfinance_period(interval: str, n_bars: int) -> str:
    """
    Selects optimal Yahoo Finance period query parameter based on interval and requested bars.
    """
    itv = interval.lower()
    if itv in ('1m', '2m'):
        return '7d'
    if itv in ('5m', '15m', '30m'):
        return '60d'
    if itv in ('1h', '60m', '4h'):
        return '730d' if n_bars > 300 else '60d'
    if itv in ('1d', 'd'):
        if n_bars > 2500:
            return 'max'
        elif n_bars > 1200:
            return '10y'
        elif n_bars > 500:
            return '5y'
        else:
            return '2y'
    if itv in ('1wk', '1w'):
        return '10y'
    if itv in ('1mo', '1mth'):
        return 'max'
    return '730d'


def _init_mt5_session() -> bool:
    """Initializes MetaTrader 5 connection if available."""
    global _mt5_initialized
    if not MT5_AVAILABLE:
        return False
    with _mt5_lock:
        try:
            term = mt5.terminal_info()
            if term is not None:
                _mt5_initialized = True
                return True
        except Exception:
            pass

        try:
            if mt5.initialize():
                _mt5_initialized = True
                return True
        except Exception:
            pass
        return False


def _get_mt5_candidate_symbols(symbol: str) -> List[str]:
    """
    Generates list of broker symbol candidates for MT5 search:
    [symbol, f"#{symbol}", f"{symbol}.us", f"{symbol}m", f"{symbol}_i"]
    """
    clean_sym = symbol.strip()
    if clean_sym.startswith('#'):
        base_sym = clean_sym[1:]
    else:
        base_sym = clean_sym

    # Strip any existing suffixes to get true base name
    for suf in ['.us', '.US', '.raw', '.RAW', '.pro', '.PRO', '_i', '_I', 'm', '+', 'c', '.ecn', '.std', '.a', '.r']:
        if base_sym.endswith(suf):
            base_sym = base_sym[:-len(suf)]
            break

    candidates = [
        clean_sym,
        f"{base_sym}.raw",
        f"{base_sym}m",
        f"{base_sym}.a",
        f"{base_sym}.ecn",
        f"{base_sym}.r",
        f"{base_sym}.pro",
        f"{base_sym}+",
        f"#{base_sym}",
        f"{base_sym}.us",
        f"{base_sym}.US",
        f"{base_sym}_i",
        base_sym,
    ]

    seen = set()
    result = []
    for c in candidates:
        if c and c not in seen:
            seen.add(c)
            result.append(c)
    return result


def fetch_mt5_candles(
    symbol: str,
    timeframe: str,
    n_bars: int = 512
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Attempts to fetch candlestick data from MetaTrader 5 using candidate prefixes/suffixes.
    Uses deep server synchronization via copy_rates_range (10y W1, 5y D1, 5y H1) with 3x retry (0.5s),
    and automatic D1 -> W1 weekly resampling fallback if W1 history < 100 bars while D1 >= 500 bars.
    Returns (DataFrame, matched_symbol) or (None, None).
    """
    if not MT5_AVAILABLE:
        return None, None

    if not _init_mt5_session():
        return None, None

    canonical_tf, tf_enum = normalize_timeframe(timeframe)
    candidates = _get_mt5_candidate_symbols(symbol)
    needed_count = max(10, int(n_bars))

    clean_sym = symbol.strip()
    base_sym = clean_sym[1:] if clean_sym.startswith('#') else clean_sym
    for suf in ['.us', '.US', '.raw', '.RAW', '.pro', '.PRO', '_i', '_I', 'm', '+', 'c', '.ecn', '.std', '.a', '.r']:
        if base_sym.endswith(suf):
            base_sym = base_sym[:-len(suf)]
            break

    with _mt5_lock:
        matched_name = None
        for cand in candidates:
            info = mt5.symbol_info(cand)
            if info is None:
                info = mt5.symbol_info(cand.upper())
            if info is not None:
                matched_name = info.name
                break

        # Fallback to catalog symbols_get for broker suffixes (.raw, m, .a, etc.)
        if matched_name is None:
            try:
                symbols = mt5.symbols_get(f"*{base_sym}*")
                if symbols:
                    chosen = None
                    for s_obj in symbols:
                        s_name = getattr(s_obj, "name", "")
                        if s_name.upper() == base_sym.upper() or s_name.upper().startswith(base_sym.upper()):
                            chosen = s_name
                            break
                    if chosen is None:
                        chosen = getattr(symbols[0], "name", "")
                    matched_name = chosen
            except Exception:
                pass

        if matched_name is None:
            return None, None

        mt5.symbol_select(matched_name, True)

        # Deep multi-year server sync bounds
        utc_to = datetime.now(timezone.utc) + timedelta(days=1)
        if canonical_tf in ('W1', '1W'):
            utc_from = utc_to - timedelta(days=365 * 10)  # 10 years ~520 weeks
        elif canonical_tf in ('D1', '1D'):
            utc_from = utc_to - timedelta(days=365 * 5)   # 5 years ~1,300 days
        elif canonical_tf in ('H1', '1H'):
            utc_from = utc_to - timedelta(days=365 * 5)   # 5 years ~31,000 hours
        else:
            utc_from = utc_to - timedelta(days=365 * 2)

        # Target bar threshold based on timeframe
        if canonical_tf in ('W1', '1W'):
            min_target_bars = min(520, needed_count)
        elif canonical_tf in ('D1', '1D'):
            min_target_bars = min(1200, needed_count)
        else:
            min_target_bars = min(100, needed_count)

        rates = None
        if hasattr(mt5, "copy_rates_range"):
            try:
                rates = mt5.copy_rates_range(matched_name, tf_enum, utc_from, utc_to)
            except Exception:
                pass

        # Retry up to 3 times with 0.5s sleep if broker synchronization delay occurs
        if rates is None or len(rates) < min_target_bars:
            for _ in range(3):
                time.sleep(0.5)
                try:
                    if hasattr(mt5, "copy_rates_range"):
                        new_rates = mt5.copy_rates_range(matched_name, tf_enum, utc_from, utc_to)
                    else:
                        new_rates = None
                    if new_rates is None or len(new_rates) < min_target_bars:
                        new_rates = mt5.copy_rates_from_pos(matched_name, tf_enum, 0, needed_count)
                    if new_rates is not None and len(new_rates) > 0:
                        rates = new_rates
                        if len(rates) >= min_target_bars:
                            break
                except Exception:
                    pass

        # Pos fallback
        if (rates is None or len(rates) < min(50, needed_count)) and hasattr(mt5, "copy_rates_from_pos"):
            try:
                fallback_rates = mt5.copy_rates_from_pos(matched_name, tf_enum, 0, needed_count)
                if fallback_rates is not None and len(fallback_rates) > 0:
                    rates = fallback_rates
            except Exception:
                pass

        # D1 -> W1 Weekly Resampling Fallback: If W1 < min_target_bars while D1 >= 500 bars
        if canonical_tf in ('W1', '1W') and (rates is None or len(rates) < min_target_bars):
            try:
                d1_from = utc_to - timedelta(days=365 * 10)
                d1_rates = mt5.copy_rates_range(matched_name, mt5.TIMEFRAME_D1, d1_from, utc_to)
                if d1_rates is None or len(d1_rates) < 500:
                    for _ in range(2):
                        time.sleep(0.5)
                        d1_rates = mt5.copy_rates_range(matched_name, mt5.TIMEFRAME_D1, d1_from, utc_to)
                        if d1_rates is not None and len(d1_rates) >= 500:
                            break
                if d1_rates is not None and len(d1_rates) >= 500:
                    df_d1 = pd.DataFrame(d1_rates)
                    df_d1['time'] = pd.to_datetime(df_d1['time'], unit='s')
                    df_d1.set_index('time', inplace=True)
                    resampled = df_d1.resample('W-FRI').agg({
                        'open': 'first',
                        'high': 'max',
                        'low': 'min',
                        'close': 'last',
                        'tick_volume': 'sum' if 'tick_volume' in df_d1.columns else 'first',
                        'real_volume': 'sum' if 'real_volume' in df_d1.columns else 'first',
                    }).dropna(subset=['open', 'high', 'low', 'close']).reset_index()
                    if len(resampled) >= 100:
                        df = resampled
                        if 'tick_volume' in df.columns:
                            df['volume'] = df['tick_volume']
                        elif 'real_volume' in df.columns:
                            df['volume'] = df['real_volume']
                        else:
                            df['volume'] = 0
                        df['tick_volume'] = df['volume']
                        for col in ['open', 'high', 'low', 'close', 'volume', 'tick_volume']:
                            if col in df.columns:
                                df[col] = pd.to_numeric(df[col], errors='coerce')
                        df = df.dropna(subset=['open', 'high', 'low', 'close'])
                        df = df.sort_values('time').drop_duplicates(subset=['time']).reset_index(drop=True)
                        df['timestamps'] = df['time']
                        return df, matched_name
            except Exception:
                pass

        if rates is not None and len(rates) >= min(10, needed_count):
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

            for col in ['open', 'high', 'low', 'close', 'volume', 'tick_volume']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')

            df = df.dropna(subset=['open', 'high', 'low', 'close'])
            df = df.sort_values('time').drop_duplicates(subset=['time']).reset_index(drop=True)
            df['timestamps'] = df['time']

            # Save cache
            try:
                data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
                os.makedirs(data_dir, exist_ok=True)
                csv_path = os.path.join(data_dir, f"{matched_name}_{canonical_tf}_{len(df)}.csv")
                df[['time', 'open', 'high', 'low', 'close', 'volume']].to_csv(csv_path, index=False)
            except Exception:
                pass

            return df, matched_name

    return None, None


def fetch_yfinance_candles(
    symbol: str,
    timeframe: str,
    n_bars: int = 512
) -> Tuple[Optional[pd.DataFrame], str]:
    """
    Fetches real market candlestick data from Yahoo Finance.
    Normalizes index timezone to tz-naive UTC/local timestamps and ensures standard column schema:
    ['time', 'open', 'high', 'low', 'close', 'tick_volume', 'volume', 'timestamps']
    """
    if not YFINANCE_AVAILABLE:
        return None, symbol

    canonical_tf, _ = normalize_timeframe(timeframe)
    ticker = clean_ticker_for_yfinance(symbol)
    interval = TIMEFRAME_TO_YFINANCE.get(canonical_tf, '1h')
    period = get_yfinance_period(interval, n_bars)

    try:
        t = yf.Ticker(ticker)
        df = t.history(period=period, interval=interval)
        
        # If history returns empty, try yf.download as fallback
        if df is None or df.empty:
            df = yf.download(ticker, period=period, interval=interval, progress=False)

        if df is None or df.empty or len(df) < 10:
            return None, ticker

        # Normalize DatetimeIndex: remove timezone to tz-naive
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        df = df.reset_index()

        # Handle MultiIndex columns if returned by yf.download
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [str(c[0]).lower() for c in df.columns]
        else:
            df.columns = [str(c).lower() for c in df.columns]

        # Resolve timestamp column name
        if 'time' not in df.columns:
            for cand_col in ['datetime', 'date', 'timestamp', 'index']:
                if cand_col in df.columns:
                    df['time'] = df[cand_col]
                    break

        if 'time' not in df.columns:
            df['time'] = pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq='1h')

        df['time'] = pd.to_datetime(df['time'])
        df['timestamps'] = df['time']

        if 'volume' not in df.columns:
            df['volume'] = 0
        df['tick_volume'] = df['volume']

        for col in ['open', 'high', 'low', 'close', 'volume', 'tick_volume']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        df = df.dropna(subset=['open', 'high', 'low', 'close'])
        df = df.sort_values('time').drop_duplicates(subset=['time']).reset_index(drop=True)

        # Cache local copy in data/
        try:
            data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
            os.makedirs(data_dir, exist_ok=True)
            csv_path = os.path.join(data_dir, f"{ticker}_{canonical_tf}_{len(df)}.csv")
            df[['time', 'open', 'high', 'low', 'close', 'volume']].to_csv(csv_path, index=False)
        except Exception:
            pass

        return df, ticker

    except Exception as e:
        print(f"[DataEngine] Yahoo Finance fetch error for {ticker} ({canonical_tf}): {e}")
        return None, ticker


def fetch_candles(
    symbol: str,
    timeframe: str = "H1",
    n_bars: int = 512
) -> CandleFetchResult:
    """
    Unified dual-source candlestick fetcher for Kronos.
    
    Pipeline Steps:
      BƯỚC 1: Heuristic symbol inspection (detects US stocks vs. Forex / Commodities).
              US Stocks (AAPL, NVDA, TSLA, etc.) ALWAYS prioritize real stock exchange feed (Yahoo Finance).
      BƯỚC 2: Search on MT5 with broker prefixes/suffixes [symbol, f"{symbol}.raw", f"{symbol}m", f"{symbol}.a", etc.].
              If found and provides >= 100 candles -> uses MT5 for Forex & Commodities.
      BƯỚC 3 (REAL DATA FALLBACK): If MT5 returns None, empty, or < 100 candles ->
              automatically switches to Yahoo Finance (yfinance) for real market OHLCV.
      BƯỚC 4: Fallback to local cached data CSV files if offline.
    """
    canonical_tf, _ = normalize_timeframe(timeframe)
    raw_sym = symbol.strip()

    # BƯỚC 1: US Stocks ALWAYS prioritize real stock exchange feed (Yahoo Finance)
    if is_likely_us_stock(raw_sym):
        yf_df, yf_ticker = fetch_yfinance_candles(raw_sym, canonical_tf, n_bars)
        if yf_df is not None and len(yf_df) >= 32:
            return CandleFetchResult(df=yf_df, symbol=yf_ticker, source='yfinance')

    # BƯỚC 2: Check MetaTrader 5 (Primary for Forex & Commodities)
    mt5_df, matched_mt5_sym = fetch_mt5_candles(raw_sym, canonical_tf, n_bars)
    min_mt5_ok = min(520, n_bars) if canonical_tf in ('W1', '1W') else min(100, n_bars)
    if mt5_df is not None and len(mt5_df) >= min_mt5_ok:
        return CandleFetchResult(df=mt5_df, symbol=matched_mt5_sym or raw_sym, source='mt5')

    # BƯỚC 3 (FALLBACK SANG REAL DATA): Yahoo Finance for Forex / Commodities if MT5 fails
    yf_df, yf_ticker = fetch_yfinance_candles(raw_sym, canonical_tf, n_bars)
    if yf_df is not None and len(yf_df) >= 32:
        return CandleFetchResult(df=yf_df, symbol=yf_ticker, source='yfinance')

    # BƯỚC 4: Fallback to local cached files in data/
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    clean_sym = clean_ticker_for_yfinance(raw_sym)
    if os.path.exists(data_dir):
        candidates = [
            os.path.join(data_dir, f) for f in os.listdir(data_dir)
            if (f.upper().startswith(f"{raw_sym.upper()}_{canonical_tf.upper()}_") or
                f.upper().startswith(f"{clean_sym.upper()}_{canonical_tf.upper()}_")) and f.endswith('.csv')
        ]
        if candidates:
            candidates.sort(key=lambda p: os.path.getsize(p), reverse=True)
            for cand_path in candidates:
                try:
                    cand_df = pd.read_csv(cand_path)
                    if 'time' in cand_df.columns and len(cand_df) >= 32:
                        cand_df['time'] = pd.to_datetime(cand_df['time'])
                        cand_df['timestamps'] = cand_df['time']
                        if 'tick_volume' not in cand_df.columns:
                            cand_df['tick_volume'] = cand_df.get('volume', 0)
                        return CandleFetchResult(df=cand_df, symbol=clean_sym, source='cache')
                except Exception:
                    pass

    return CandleFetchResult(df=None, symbol=raw_sym, source='none')
