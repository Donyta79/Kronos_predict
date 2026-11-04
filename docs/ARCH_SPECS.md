# KRONOS ARCHITECTURAL SPECIFICATIONS & CODE HARNESS

> **Document Status**: DRAFT FOR ARCHITECTURAL REVIEW  
> **Author**: Principal Software Architect  
> **Target Version**: Kronos v1.2 (MT5 Asset Explorer & Live Forecasting Integration)  
> **Scope**: Read-Only Architectural Assessment, Data Contracts & Safety Harness  

---

## 1. CODE GRAPH & DATA FLOW ARCHITECTURE

### 1.1 Architecture Overview

The Kronos platform consists of a three-tier architecture:
1. **Presentation Layer**: Single-page application (`webui/templates/index.html`) using Vanilla ES6+, Plotly.js for interactive financial charting, Axios for REST communication, and custom range-slider controls.
2. **Application Layer (Flask Controller)**: `webui/app.py` running on Port 7070, orchestrating model lifecycle, dataset ingestion, and live MetaTrader 5 IPC communications.
3. **Model & Inference Layer**: `model/kronos.py` & `model/module.py` providing the `KronosTokenizer` (Binary Spherical Quantization) and `Kronos` foundation model with autoregressive decoding.

```mermaid
graph TD
    subgraph UI ["Presentation Layer (WebUI)"]
        UI_Model["Model Selector & Status<br/>(#model-select, #load-model-btn)"]
        UI_MT5["MT5 Asset Explorer & Fetcher<br/>(#mt5-symbol, #mt5-timeframe, #fetch-mt5-btn)"]
        UI_CSV["Data File Manager<br/>(#data-file-select, #load-data-btn)"]
        UI_Slider["Time Window Range Slider<br/>(400 Lookback + 120 Forecast)"]
        UI_Plotly["Plotly Chart Engine<br/>(#chart, #comparison-section)"]
    end

    subgraph Backend ["Backend Controller (webui/app.py : 7070)"]
        API_Model["Model Handlers<br/>/api/load-model<br/>/api/model-status<br/>/api/available-models"]
        API_Data["Data Handlers<br/>/api/data-files<br/>/api/load-data"]
        API_MT5["MT5 IPC Handlers<br/>/api/fetch_mt5<br/>[Proposed: /api/mt5/symbols]<br/>[Proposed: /api/mt5/fetch_candles]"]
        API_Predict["Inference Pipeline<br/>/api/predict"]
        GlobalState["Global Runtime State<br/>tokenizer, model, predictor<br/>current_df, current_data_file"]
    end

    subgraph ModelLayer ["Model & Inference Engine (model/)"]
        Predictor["KronosPredictor<br/>(calc_time_stamps, normalization)"]
        Tokenizer["KronosTokenizer<br/>(BSQuantizer: 8-bit s1 + 8-bit s2)"]
        FoundationModel["Kronos Transformer<br/>(Decoder-only: decode_s1 + decode_s2)"]
        InferenceLoop["auto_regressive_inference<br/>(Rolling Context Buffer 512)"]
    end

    subgraph Storage ["Storage & External Systems"]
        MT5_Terminal["MetaTrader 5 Terminal<br/>(Windows IPC C-Extension)"]
        CSV_Storage["File System (data/*.csv)"]
        Results_Storage["Prediction Archive<br/>(webui/prediction_results/*.json)"]
    end

    %% UI to Backend
    UI_Model -->|HTTP POST| API_Model
    UI_MT5 -->|HTTP POST| API_MT5
    UI_CSV -->|HTTP POST| API_Data
    UI_Slider -.->|Params| API_Predict
    UI_Plotly <-->|JSON Figure| Backend

    %% Backend Internals
    API_MT5 --> MT5_Terminal
    API_MT5 --> CSV_Storage
    API_Data --> CSV_Storage
    API_Model --> GlobalState
    API_Data --> GlobalState
    API_MT5 --> GlobalState
    API_Predict --> GlobalState
    API_Predict --> Predictor
    API_Predict --> Results_Storage

    %% Model Flow
    Predictor --> Tokenizer
    Predictor --> FoundationModel
    Predictor --> InferenceLoop
```

---

### 1.2 End-to-End Forecasting Data Flow Sequence

```mermaid
sequenceDiagram
    autonumber
    actor User as Trader / User
    participant UI as WebUI (index.html)
    participant Flask as Flask Server (app.py)
    participant MT5 as MetaTrader 5 Terminal
    participant Disk as Local Storage (data/)
    participant Model as KronosPredictor (CPU)

    %% Step 1: Model Loading
    User->>UI: Select "Kronos-base" & click "Load Model"
    UI->>Flask: POST /api/load-model { model_key: "kronos-base", device: "cpu" }
    Flask->>Model: KronosTokenizer.from_pretrained() & Kronos.from_pretrained()
    Flask-->>UI: 200 OK { success: true, model_info: {...} }

    %% Step 2: MT5 Live Candle Retrieval
    User->>UI: Enter "XAUUSD", Timeframe "H1" & click "Get MT5 Data"
    UI->>Flask: POST /api/fetch_mt5 { symbol: "XAUUSD", timeframe: "H1", count: 520 }
    Flask->>MT5: mt5.copy_rates_from_pos("XAUUSD", TIMEFRAME_H1, 0, 520)
    MT5-->>Flask: rates array (time, open, high, low, close, tick_volume, spread)
    Flask->>Disk: Save data/XAUUSD_H1_latest.csv
    Flask->>Flask: Store in global `current_df` & `current_data_file`
    Flask-->>UI: 200 OK { count: 520, latest_close: 3924.34, chart: PlotlyJSON }
    UI->>UI: Render live candlestick chart in #chart

    %% Step 3: Autoregressive Forecast
    User->>UI: Click "Start Prediction"
    UI->>Flask: POST /api/predict { file_path: "...", lookback: 400, pred_len: 120, T: 1.0, top_p: 0.9 }
    Flask->>Flask: Extract x_df (first 400), y_actual (remaining 120)
    Flask->>Model: predictor.predict(df, x_timestamp, y_timestamp, pred_len=120)
    Note over Model: 1. Normalization & Clip (-5 to +5)<br/>2. BSQ Tokenization<br/>3. Autoregressive roll-out (120 steps)<br/>4. Inverse scale
    Model-->>Flask: pred_df (120 rows OHLCV)
    Flask->>Disk: Archive webui/prediction_results/prediction_*.json
    Flask-->>UI: 200 OK { chart: 3-Trace Plotly, error_stats: {mae, rmse, mape} }
    UI->>UI: Display historical, predicted, and actual comparison candles
```

---

### 1.3 Global State Inventory (`webui/app.py`)

| Global Variable | Data Type | Initialization | Thread Safety | Lifetime & Role |
| :--- | :--- | :--- | :--- | :--- |
| `tokenizer` | `Optional[KronosTokenizer]` | `None` | Read-only after load | Retains HuggingFace PyTorch tokenizer weights. Loaded once via `/api/load-model`. |
| `model` | `Optional[Kronos]` | `None` | Read-only after load | Retains autoregressive transformer model weights on CPU. |
| `predictor` | `Optional[KronosPredictor]` | `None` | Read-only after load | Orchestrates tensor conversion, normalization, and inference execution. |
| `current_df` | `Optional[pd.DataFrame]` | `None` | Mutated by load/fetch | Cached in-memory copy of the active dataset. |
| `current_data_file` | `Optional[str]` | `None` | Mutated by load/fetch | File path string pointing to the currently active CSV/feather file. |
| `AVAILABLE_MODELS` | `Dict[str, Dict]` | Constant Dict | Immutable | Model repository metadata for HuggingFace downloads. |
| `MT5_TIMEFRAMES` | `Dict[str, int]` | Constant Dict | Immutable | Mapping table connecting timeframe codes (`M1`..`MN1`) to MT5 C-constants. |
| `MODEL_AVAILABLE` | `bool` | Constant bool | Immutable | Environment flag indicating successful import of the `model` module. |
| `MT5_AVAILABLE` | `bool` | Constant bool | Immutable | Environment flag indicating availability of `MetaTrader5` package. |

---

### 1.4 API Endpoints Registry (Port 7070)

| Endpoint | HTTP Method | Input Parameters | Output Response Summary | Functional Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `/` | `GET` | None | HTML template | Serves the single-page application `index.html`. |
| `/api/available-models` | `GET` | None | `{ models: {...}, model_available: bool }` | Supplies the dropdown with available Kronos models. |
| `/api/model-status` | `GET` | None | `{ available: bool, loaded: bool, current_model: {...} }` | Reports active model state, device, and class name. |
| `/api/load-model` | `POST` | `{ model_key, device }` | `{ success: bool, message: str, model_info: {...} }` | Instantiates tokenizer, model, and predictor on specified device (CPU). |
| `/api/data-files` | `GET` | None | `[ { name, path, size }, ... ]` | Scans `data/` directory and returns all CSV/feather files. |
| `/api/load-data` | `POST` | `{ file_path }` | `{ success, data_info, chart, message }` | Loads disk file into `current_df`, computes time frequency and summary stats. |
| `/api/predict` | `POST` | `{ file_path, lookback, pred_len, start_date, temperature, top_p, sample_count }` | `{ success, prediction_type, chart, prediction_results, actual_data, has_comparison }` | Runs 120-step autoregressive prediction, computes validation metrics, exports JSON. |
| `/api/fetch_mt5` | `POST` | `{ symbol, timeframe, count }` | `{ success, symbol, timeframe, count, latest_close, file_path, data_info, chart }` | Connects to MT5, pulls historical rates, generates CSV, updates global state. |

---

### 1.5 Strict Input Data Specification for `Kronos-base` on CPU

The model architecture imposes strict tensor contract constraints. Any deviation will trigger shape mismatch or NaN propagation.

#### Required DataFrame Columns & Types
| Column Name | Semantic Role | Constraint | Missing Value Handling |
| :--- | :--- | :--- | :--- |
| `open` | Bar Open Price | `float32`, strictly $> 0$, non-null | Fatal error if missing or NaN |
| `high` | Bar High Price | `float32`, strictly $\ge open, low, close$ | Fatal error if missing or NaN |
| `low` | Bar Low Price | `float32`, strictly $\le open, high, close$ | Fatal error if missing or NaN |
| `close` | Bar Close Price | `float32`, strictly $> 0$, non-null | Fatal error if missing or NaN |
| `volume` | Tick or Real Volume | `float32`, strictly $\ge 0$ | Automatically imputed to `0.0` if omitted |
| `amount` | Traded Turnover | `float32`, strictly $\ge 0$ | Automatically imputed to `volume * mean(O,H,L,C)` |

#### Timestamp Tensor Contract
- **Object Type**: Must be a `pd.Series` with an accessible `.dt` accessor (e.g. `df['timestamps']`).  
  > [!CAUTION]
  > Passing a `pd.DatetimeIndex` directly into `calc_time_stamps()` causes an immediate `AttributeError: 'DatetimeIndex' object has no attribute 'dt'`. It must always be wrapped in `pd.Series(index)`.
- **Temporal Dimensions ($d_{time} = 5$)**:
  1. `minute`: $0 \dots 59$
  2. `hour`: $0 \dots 23$
  3. `weekday`: $0 \dots 6$ (Monday = 0, Sunday = 6)
  4. `day`: $1 \dots 31$
  5. `month`: $1 \dots 12$

#### Tensor Shapes & Memory Layout
| Tensor Symbol | Internal Shape | Data Type | Device Target | Description |
| :--- | :--- | :--- | :--- | :--- |
| `x` | `(1, lookback, 6)` | `torch.float32` | `torch.device('cpu')` | Normalized historical OHLCV + Amount. |
| `x_stamp` | `(1, lookback, 5)` | `torch.float32` | `torch.device('cpu')` | Historical time feature matrix. |
| `y_stamp` | `(1, pred_len, 5)` | `torch.float32` | `torch.device('cpu')` | Future forecast time feature matrix. |
| `full_stamp` | `(1, lookback + pred_len, 5)` | `torch.float32` | `torch.device('cpu')` | Concatenated continuous time matrix. |
| `x_token` | `Tuple[Tensor, Tensor]` | `torch.int64` | `torch.device('cpu')` | Tokenized pre-tokens `(1, T)` and post-tokens `(1, T)`. |
| `pre_buffer` | `(1, max_context)` | `torch.int64` | `torch.device('cpu')` | Rolling context buffer ($512$ tokens for `Kronos-base`). |

#### Normalization Formula
Prior to quantization, continuous features are normalized across the historical window:
$$\mu = \frac{1}{T} \sum_{t=1}^T x_t, \quad \sigma = \sqrt{\frac{1}{T} \sum_{t=1}^T (x_t - \mu)^2}$$
$$x_{norm} = \text{clip}\left(\frac{x - \mu}{\sigma + 10^{-5}}, -5.0, 5.0\right)$$
Forecasts $\hat{x}_{norm}$ from the decoder are inverted back to original price levels:
$$\hat{x} = \hat{x}_{norm} \cdot (\sigma + 10^{-5}) + \mu$$

---

## 2. SPECIFICATION: MT5 SYMBOL EXPLORER & SELECTOR

### 2.1 MetaTrader 5 C-API Analysis (Windows)

The MetaTrader 5 Python client interfaces directly with `terminal64.exe` via shared memory and local IPC.
- `mt5.symbols_total()`: Returns the total count of symbols registered by the broker (e.g. 8,314 symbols on IC Markets).
- `mt5.symbols_get(group="*")`: Retrieves an array of `SymbolInfo` named tuples.
- `symbol.path`: Provides the hierarchical broker taxonomy, e.g.:
  - `Forex\Majors\EURUSD`
  - `Commodities\Metals\XAUUSD`
  - `Crypto\Crypto Alts\ETHUSD`
  - `Indices\Indices Spot\Major Spot Indices\US30`
  - `Stock CFD's\US\AAPL`
- `symbol.visible`: Indicates if the asset is currently enabled in Market Watch. Fetching rates for non-visible symbols can return `None` unless `mt5.symbol_select(symbol, True)` is explicitly called first.
- `symbol.trade_mode`:
  - `0` (`SYMBOL_TRADE_MODE_DISABLED`): Trading disabled.
  - `1` (`SYMBOL_TRADE_MODE_LONGONLY`): Buy only.
  - `2` (`SYMBOL_TRADE_MODE_SHORTONLY`): Sell only.
  - `3` (`SYMBOL_TRADE_MODE_CLOSEONLY`): Close positions only.
  - `4` (`SYMBOL_TRADE_MODE_FULL`): Unrestricted trading.

---

### 2.2 Asset Taxonomy Standardization

To decouple the UI from varying broker folder naming schemes, the backend must normalize `symbol.path` into 6 canonical asset classes:

```mermaid
graph LR
    Path["Raw MT5 Symbol Path"] --> Parser["Path Classifier Engine"]
    Parser --> Forex["Forex (Majors, Minors, Exotics)"]
    Parser --> Metals["Metals (Gold, Silver, Platinum)"]
    Parser --> Crypto["Crypto (BTC, ETH, Alts)"]
    Parser --> Indices["Indices (US30, NAS100, SPX500, DAX)"]
    Parser --> Commodities["Commodities (Oil, Gas, Agriculture)"]
    Parser --> Stocks["Stock CFDs (US, EU, HK Equities)"]
```

| Canonical Class | Path Pattern Matching Rules | Representative Symbols |
| :--- | :--- | :--- |
| `Metals` | Path contains `Metals` or `Metal Futures`, or symbol starts with `XAU`, `XAG`, `XPT`, `XPD` | `XAUUSD`, `XAGUSD`, `GOLD` |
| `Forex` | Path contains `Forex`, or currency pair matching ISO 4217 standard (excluding crypto/metals) | `EURUSD`, `GBPUSD`, `USDJPY` |
| `Crypto` | Path contains `Crypto`, or symbol contains `BTC`, `ETH`, `SOL`, `XRP`, `DOGE` | `BTCUSD`, `ETHUSD`, `SOLUSD` |
| `Indices` | Path contains `Indices` or `Index`, or symbol in `US30`, `NAS100`, `SPX500`, `GER40` | `US30`, `USTEC`, `NAS100` |
| `Commodities` | Path contains `Commodities`, `Energies`, `Oil`, `Gas`, `Softs` | `USOUSD`, `UKOUSD`, `NGAS` |
| `Stocks` | Path contains `Stock`, `Equities`, `Shares`, or ends in exchange code | `AAPL`, `TSLA`, `NVDA`, `MSFT` |

---

### 2.3 API Contract: `/api/mt5/symbols`

#### Request Specification
- **Method**: `GET` (or `POST`)
- **Query Parameters**:
  - `group` (string, optional, default: `"all"`): Filter by canonical class (`"all"`, `"metals"`, `"forex"`, `"crypto"`, `"indices"`, `"commodities"`, `"stocks"`).
  - `search` (string, optional, default: `""`): Search query matched against symbol name and description (case-insensitive).
  - `market_watch_only` (bool, optional, default: `false`): If `true`, returns only symbols where `visible == True`.
  - `limit` (int, optional, default: `100`, max: `500`): Protects against transmitting 8,000+ items over the wire.

#### Response Specification (200 OK)
```json
{
  "success": true,
  "total_found": 18,
  "category_counts": {
    "Metals": 6,
    "Forex": 60,
    "Crypto": 18,
    "Indices": 26,
    "Commodities": 31,
    "Stocks": 8152
  },
  "symbols": [
    {
      "name": "XAUUSD",
      "display_name": "XAUUSD (Gold vs US Dollar)",
      "category": "Metals",
      "path": "Commodities\\Metals\\XAUUSD",
      "description": "Gold vs US Dollar",
      "digits": 2,
      "spread": 15,
      "bid": 3925.97,
      "ask": 3926.12,
      "visible": true,
      "trade_mode": 4,
      "trade_mode_desc": "Full Access",
      "market_status": "open"
    }
  ]
}
```

---

### 2.4 API Contract: `/api/mt5/fetch_candles`

#### Request Specification
- **Method**: `POST`
- **Headers**: `Content-Type: application/json`
- **Body Schema**:
```json
{
  "symbol": "XAUUSD",
  "timeframe": "H1",
  "count": 520,
  "auto_select": true
}
```

#### Response Specification (200 OK)
```json
{
  "success": true,
  "symbol": "XAUUSD",
  "resolved_symbol": "XAUUSD",
  "timeframe": "H1",
  "count": 520,
  "latest_close": 3924.34,
  "latest_time": "2026-11-03T05:00:00",
  "file_path": "D:\\PROJECTS\\Kronos\\data\\XAUUSD_H1_latest.csv",
  "file_name": "XAUUSD_H1_latest.csv",
  "market_status": "open",
  "data_info": {
    "rows": 520,
    "columns": ["time", "open", "high", "low", "close", "volume", "timestamps"],
    "start_date": "2026-10-01T15:00:00",
    "end_date": "2026-11-03T05:00:00",
    "price_range": {
      "min": 3870.21,
      "max": 4227.79
    },
    "prediction_columns": ["open", "high", "low", "close", "volume"],
    "timeframe": "H1"
  },
  "chart": "{\"data\": [...], \"layout\": {...}}",
  "message": "Successfully fetched 520 candles for XAUUSD (H1). Latest close: 3924.3400"
}
```

---

### 2.5 Resiliency & Fallback Mechanics

#### Broker Suffix Resolution Engine
Brokers append proprietary suffixes to denote account types:
- ECN/Raw: `EURUSD.raw`, `XAUUSD.raw`, `XAUUSD.pro`
- Standard/Micro: `EURUSDm`, `XAUUSDmicro`
- Zero-Spread/Cent: `EURUSDz`, `EURUSDc`, `EURUSD+`

```mermaid
flowchart TD
    Input["User Input Symbol<br/>(e.g. 'XAUUSD')"] --> DirectCheck{"Exact match in<br/>mt5.symbols_get()?"}
    DirectCheck -- Yes --> FoundDirect["Use Exact Symbol"]
    DirectCheck -- No --> SuffixScan["Suffix Resolution Engine"]
    
    SuffixScan --> MatchSuffix{"Pattern Search:<br/>symbol + ['.raw', 'm', '.pro', '+', 'c']"}
    MatchSuffix -- Found --> FoundSuffix["Resolve to Broker Suffix<br/>(e.g. 'XAUUSD.raw')"]
    MatchSuffix -- Not Found --> CurrencyCheck{"Match via Base/Profit Currency:<br/>currency_base == 'XAU' &&<br/>currency_profit == 'USD'"}
    
    CurrencyCheck -- Found --> FoundCurrency["Resolve via Currency Tuple"]
    CurrencyCheck -- Not Found --> DescriptionFuzzy{"Fuzzy Search Description:<br/>'Gold' in symbol.description"}
    
    DescriptionFuzzy -- Found --> FoundDesc["Resolve via Description"]
    DescriptionFuzzy -- Not Found --> FailReturn["Return HTTP 404:<br/>'Symbol not found on broker server'"]
```

#### Weekend / Closed Market Handling
1. **Rates Availability**: MT5 stores completed candles in local history cache. Calling `mt5.copy_rates_from_pos(symbol, tf, 0, count)` during weekends or market closures returns the most recent 520 closed candles without error.
2. **Status Notification**: The endpoint compares `symbol_info.time` and bar timestamps with system clock:
   - If market is closed: return `market_status: "closed"`.
   - The UI displays an informational badge: *"Market Closed. Displaying latest historical data as of [date]."*, allowing technical forecasting on offline data without hindrance.

---

## 3. SAFETY HARNESS & CODEBASE PROTECTION RULES

### 3.1 Principle 1: MT5 Process & Session Isolation

> [!IMPORTANT]
> MetaTrader 5 Python API uses shared Windows IPC. Calling `mt5.shutdown()` inside an active process severs connection handles for all threads in that process.

1. **Elimination of Per-Request `shutdown()`**:
   - Calling `mt5.initialize()` and `mt5.shutdown()` per request creates 200–500ms IPC reconnect overhead and terminates concurrent background tasks.
   - **Architectural Solution**: Implement a thread-safe singleton `MT5SessionManager`.
2. **Concurrency Serialization via `threading.RLock`**:
   - The MT5 Python C-extension is not guaranteed to be thread-safe under concurrent multi-threaded requests.
   - All calls to `mt5.copy_rates_from_pos()`, `mt5.symbols_get()`, and `mt5.symbol_info()` must be guarded by an internal re-entrant lock.
3. **Application Exit Cleanup**:
   - Register shutdown exclusively via `atexit.register(mt5.shutdown)` to guarantee orderly release only when the Flask process terminates.

```python
# Pattern: Thread-Safe Persistent MT5 Session Manager
import threading
import atexit
import MetaTrader5 as mt5

class MT5SessionManager:
    _lock = threading.RLock()
    _initialized = False

    @classmethod
    def get_connection(cls):
        with cls._lock:
            if not cls._initialized:
                if not mt5.initialize():
                    err = mt5.last_error()
                    raise RuntimeError(f"MT5 initialization failed: {err}")
                cls._initialized = True
                atexit.register(cls.cleanup)
            return mt5

    @classmethod
    def cleanup(cls):
        with cls._lock:
            if cls._initialized:
                mt5.shutdown()
                cls._initialized = False
```

---

### 3.2 Principle 2: PyTorch CPU Memory & Execution Harness

> [!WARNING]
> Kronos runs on CPU in this production environment. Uncontrolled tensor accumulation in autoregressive loops will cause memory growth and CPU thread starvation.

1. **Zero CUDA Invocation Rule**:
   - Strictly prohibit any unshielded `.cuda()` or `to("cuda")` calls.
   - Enforce device binding exclusively as:
     ```python
     device = torch.device("cpu")
     ```
2. **Context Manager Autograd Isolation**:
   - All evaluation and prediction routines must execute within `torch.no_grad()` to prevent PyTorch from constructing dynamic execution graphs:
     ```python
     with torch.no_grad():
         pred_df = predictor.predict(...)
     ```
3. **Immediate Tensor Dereferencing & Garbage Collection**:
   - Autoregressive generation creates intermediary tensors for 120 steps (`generated_pre`, `generated_post`, buffers).
   - Once `preds = z.cpu().numpy()` is extracted, local tensor variables must be cleared and `gc.collect()` explicitly invoked to return memory to the OS.
4. **Timestamp Continuity Protection**:
   - Guarantee `x_timestamp` and `y_timestamp` passed to `KronosPredictor` are `pd.Series` with valid `.dt` accessors, completely avoiding `DatetimeIndex` attribute bugs.

---

### 3.3 Principle 3: UI Preservation & Component Isolation

> [!NOTE]
> The existing Kronos WebUI features a carefully calibrated CSS grid and Plotly dashboard. The MT5 Explorer must be integrated via non-destructive modular expansion.

1. **DOM Namespace Isolation**:
   - All new HTML elements for MT5 Symbol Explorer must reside inside a dedicated container:
     ```html
     <div id="mt5-explorer-widget" class="mt5-widget-container">...</div>
     ```
   - All CSS classes must use the distinct prefix `.mt5-exp-*` (e.g. `.mt5-exp-badge`, `.mt5-exp-search`, `.mt5-exp-dropdown`) to eliminate any chance of style collision with `.control-panel` or `.form-group`.
2. **Preservation of Core Controls**:
   - The native CSV dropdown (`#data-file-select`), manual file loader (`#load-data-btn`), and sliding time-window (`.time-window-container`) must remain fully functional.
   - When MT5 fetches data, it should seamlessly populate the existing file dropdown as a first-class citizen, enabling standard workflow re-entry.
3. **Responsive Non-Breaking Layout**:
   - The MT5 Explorer widget must adhere to the left column width constraint (`max-width: 100%` inside `.control-panel`), using collapsible accordions or modal pickers rather than wide horizontal expansions that break the 2-column grid.

---

## 4. ARCHITECTURAL APPROVAL CHECKLIST

Before progressing to implementation, verify:
- [x] Code Graph and Data Flow mapped from UI to foundation model layers.
- [x] Global variables and Port 7070 API endpoints completely documented.
- [x] Tensor and input constraints for `Kronos-base` on CPU formally specified.
- [x] Canonical 6-group asset taxonomy designed for MT5 symbols.
- [x] API contracts for `/api/mt5/symbols` and `/api/mt5/fetch_candles` drafted.
- [x] Fallback mechanisms for broker suffixes and market closure formulated.
- [x] Thread-safe MT5 session isolation pattern established (no per-request `shutdown`).
- [x] PyTorch CPU safety harness and UI non-regression rules enforced.

