# 🗺️ BẢN ĐỒ KIẾN TRÚC MÃ NGUỒN (CODE MAP) - KRONOS BACKEND

Bản tài liệu neo ngữ cảnh kiến trúc hệ thống backend **Kronos Time-Series Forecasting Platform**, sử dụng nền tảng mô hình nền tảng **Google TimesFM 2.0 (500M)** kết hợp động cơ dữ liệu nạp kép **Dual-Source Market Data Engine (MetaTrader 5 + Yahoo Finance Fallback)** và động cơ tự động hiệu chỉnh sai số **Walk-Forward Calibration**.

---

## 1. Cấu trúc Thư mục Toàn dự án

```text
d:\PROJECTS\Kronos\
├── CODE_MAP.md                      # Bản đồ kiến trúc mã nguồn & danh mục API (File này)
├── SYSTEM_MANUAL.md                 # Sổ tay thông số kỹ thuật & thuật toán định lượng
├── CHECKPOINT_ANCHOR.md             # Báo cáo mốc kiểm soát, trạng thái & kế hoạch TO-DO
│
├── kronos/                          # Gói dịch vụ cốt lõi Kronos Core Services
│   └── services/
│       ├── __init__.py
│       ├── audit_logger.py          # Hệ thống Audit Log Thread-Safe, Diagnostic Tracing & FastAPI Middleware
│       ├── calibrate_service.py     # Động cơ Thích ứng Dữ liệu 3 Cấp độ & Bảo vệ Khung Tuần W1
│       └── forecast_service.py      # Dịch vụ Dự báo, Signal Engine & Quản trị Bộ nhớ PyTorch
│
├── webui/                           # Backend Flask Core & Giao diện Điều khiển
│   ├── app.py                       # HTTP Flask Server (Port 7070), Quản lý Session MT5, Signal API
│   ├── data_engine.py               # Dual-Source Market Data Engine (MT5 Broker + yfinance Real Data Fallback)
│   ├── calibration.py               # Engine Walk-Forward Rolling Backtesting & Hiệu chỉnh sai số (mu, k)
│   ├── calibrate_service.py         # Mirror re-export từ kronos.services.calibrate_service
│   ├── forecast_service.py          # Mirror re-export từ kronos.services.forecast_service
│   ├── audit_logger.py              # Mirror re-export từ kronos.services.audit_logger
│   ├── run.py                       # CLI Runner & Entry point
│   ├── templates/
│   │   └── index.html               # Frontend HTML5/JS Dashboard (Plotly, Full-screen Fluid Layout)
│   └── prediction_results/          # Bộ nhớ đệm kết quả dự báo cục bộ
│
├── logs/                            # Thư mục lưu trữ nhật ký Audit & Vết chẩn đoán
│   ├── .gitkeep                     # Giữ khung thư mục logs trên Git
│   └── kronos_audit.log             # Rotating File Log (5MB x 2 backups, delay=True, thread-safe lock)
│
├── data/                            # Kho Dữ liệu & Hồ sơ Hiệu chỉnh
│   ├── profiles/                    # Metadata profiles (.json) lưu tham số Bias (mu), Gain (k), Metrics
│   │   ├── calib_{SYM}_{TF}_L{L}_H{H}_S{S}_W{W}.json  # Hồ sơ hiệu chỉnh chuẩn hóa
│   │   └── calib_{SYM}_{TF}_latest.json               # Alias truy vấn nhanh cho Agent
│   ├── calibration/                 # Thư mục mirror hồ sơ hiệu chỉnh (tương thích ngược)
│   └── *.csv                        # Bộ nhớ đệm nến OHLCV xuất từ MT5 Terminal & yfinance
│
├── tests/                           # Hệ thống Kiểm thử Tự động (Pytest)
│   ├── test_adaptive_calibration.py # Tests: 3 Kịch bản Thích ứng W1, Zero-division, Timeout 30s, Sanitize NaN/Inf
│   ├── test_audit_logger.py         # Tests: Audit logging, non-blocking queue, rotation, diagnostics, FastAPI
│   ├── test_data_fetch.py           # Unit & Integration tests: Dual-source MT5 + yfinance fallback, Cổ phiếu Mỹ
│   ├── test_calibration.py          # Unit tests: Thuật toán Walk-Forward, OLS, Phân vị lỗi
│   ├── test_headless_flow.py        # Integration tests: Check profile, Run calibration, Signal API
│   ├── test_mt5_selector.py         # Tests: MT5 session preservation, symbols selector, adaptive history
│   ├── test_plotly_serialization.py # Tests: Plotly JSON chart serialization
│   └── test_timesfm_mt5.py          # End-to-end TimesFM 2.0 500M inference tests
│
├── model/                           # Thư mục mô hình Kronos Foundation gốc (Legacy)
└── requirements.txt                 # Khai báo phụ thuộc Python (TimesFM, MT5, yfinance, Flask, Plotly...)
```

---

## 2. Chi tiết Các Thành phần Trọng tâm

### 2.1. [`webui/app.py`](file:///d:/PROJECTS/Kronos/webui/app.py) - Dịch vụ Trung tâm (Port 7070)
- **Khởi tạo & Quản lý Mô hình:** Tải checkpoint PyTorch chính thức `google/timesfm-2.0-500m-pytorch` với ngữ cảnh mở rộng `context_len=1024`, `horizon_len=128`, chạy trên `cpu` (hoặc CUDA tự động nếu khả dụng).
- **Session Manager MT5 (`MT5SessionManager`):** Duy trì kết nối socket liên tục (Persistent IPC) tới MetaTrader 5 Terminal bằng khóa tương hỗ `threading.RLock()`, ngăn chặn việc đóng mở session liên tục gây nghẽn terminal.
- **Phân giải Ký hiệu Broker (`resolve_mt5_symbol`):** Tự động phát hiện và ánh xạ symbol người dùng nhập (e.g. `XAUUSD`, `BTCUSD`) sang tên tương thích với tài khoản broker (e.g. `XAUUSDm`, `BTCUSD.raw`, `XAUUSD+`).
- **Data Engine Đồng nhất & Tích hợp:** Nhận nến chuẩn hóa từ `webui/data_engine.py`, hỗ trợ co giãn cửa sổ (`actual_windows`), phục vụ WebUI, Telegram Bot và External Agents.
- **Signal Engine:** Tính toán độ dốc Linear Regression Slope $S$, tỷ số tín hiệu trên nhiễu $\text{SNR}$, quyết định hành động giao dịch (`BUY` / `STRONG_BUY` / `SELL` / `STRONG_SELL` / `HOLD`), và tính mức dừng lỗ/chốt lời động (Dynamic SL/TP) theo tỷ lệ Risk/Reward Ratio 1.4.

### 2.2. [`webui/data_engine.py`](file:///d:/PROJECTS/Kronos/webui/data_engine.py) - Động cơ Dữ liệu Nạp Kép (Dual-Source)
- **Hàm Tổng hợp `fetch_candles(symbol, timeframe, n_bars=512)`:**
  1. **BƯỚC 1 - Heuristic Symbol Inspection:** Nhận diện ký hiệu broker CFD (`#AAPL`, `AAPL.us`, `NVDA_i`, `MSFTm`) và tách lọc về canonical ticker (`AAPL`, `NVDA`).
  2. **BƯỚC 2 - Quét Broker MT5:** Thử nghiệm lần lượt danh sách tiền tố/hậu tố `[symbol, f"#{symbol}", f"{symbol}.us", f"{symbol}m", f"{symbol}_i"]`. Nếu tìm thấy trên MT5 và nạp đủ $\ge 100$ nến $\rightarrow$ ưu tiên sử dụng nến MT5.
  3. **BƯỚC 3 - Fallback Thị trường Thật (yfinance):** Nếu MT5 trả về `None`, rỗng hoặc thiếu nến ($< 100$ nến) $\rightarrow$ tự động chuyển sang tải nến thật từ Yahoo Finance (`yfinance.Ticker`).
     - Tự động chuyển đổi timeframe: `H1 -> '1h'`, `D1 -> '1d'`, `M15 -> '15m'`, `H4 -> '4h'`.
     - Tự động khử múi giờ (`tz_localize(None)`) để đồng nhất kiểu `datetime64[ns]` tz-naive.
     - Chuẩn hóa cấu trúc cột: `['time', 'open', 'high', 'low', 'close', 'tick_volume', 'volume', 'timestamps']`.
     - Tự động lưu cache CSV cục bộ tại `data/{TICKER}_{TF}_{N}.csv`.
  4. **BƯỚC 4 - Fallback Cache Ngoại tuyến:** Nếu mất kết nối internet/broker, nạp từ file CSV lớn nhất trong thư mục `data/`.

### 2.3. [`webui/calibration.py`](file:///d:/PROJECTS/Kronos/webui/calibration.py) - Động cơ Tự động Hiệu chỉnh
- **Lớp `WalkForwardCalibrator`:** Thực hiện trượt rolling-window qua lịch sử nến, đánh giá mức độ tin cậy và sai số giữa đường dự báo của TimesFM so với diễn biến giá thực tế.
- **Suy luận Hàng loạt (Batched Inference):** Hỗ trợ `batch_predictor_fn` với `batch_size=10`, gom nhóm 50 cửa sổ trượt thành 5 forward passes trên CPU, giúp giảm thời gian chạy từ >2 phút xuống còn **~35 giây**.
- **Hệ số Hiệu chỉnh Tuyến tính:**
  - $\mu_{\text{bias}}$ (Systematic Bias): Đo lường thiên lệch dự báo (đoán già hay đoán non).
  - $k$ (Dynamic Slope Gain): Hệ số hồi quy OLS co giãn biên độ dao động, giới hạn an toàn trong khoảng $[0.1, 3.5]$.
  - Dải biên phân vị thực nghiệm ($p_{05}, p_{95}$): Dùng xây dựng dải tin cậy 90% (Empirical Quantile Bounds).
- **Tích hợp Diagnostic Tracer:** Hỗ trợ tham số `tracer` ghi nhận chi tiết thời gian suy luận TimesFM và thời gian tính toán từng bước trượt (sliding step timing).
- **Quản lý Profile Metadata:** Lưu trữ và nạp thông số hiệu chỉnh theo chuẩn JSON vào `data/profiles/`.

### 2.4. [`kronos/services/audit_logger.py`](file:///d:/PROJECTS/Kronos/kronos/services/audit_logger.py) - Hệ thống Audit Log & Diagnostic Tracing
- **Bộ ghi Xoay vòng Chuẩn hóa (Rotating File Logger):** Ghi toàn bộ vết kiểm toán vào `logs/kronos_audit.log` với giới hạn xoay vòng `maxBytes=10MB`, `backupCount=5`.
- **Cơ chế Đệm Bất đồng bộ (Non-blocking Queue Buffering):** Sử dụng `QueueHandler` và `QueueListener` chạy trên luồng nền daemon, đảm bảo độ trễ ghi log $<0.05\text{ms}$ và không làm suy giảm hiệu năng API.
- **Chuẩn hóa Định dạng Kép (Console màu + JSON Structured File):**
  - Prefix tiêu chuẩn: `[YYYY-MM-DD HH:MM:SS] [LEVEL] [REQUEST_ID] [SYMBOL_TF] - Message`.
  - Console Terminal: Định dạng màu ANSI (Cyan cho Request ID, Magenta cho Cặp tiền, Green/Yellow/Red cho Severity).
  - File Log: Message là chuỗi JSON có cấu trúc đầy đủ: `request_id`, `timestamp`, `symbol`, `timeframe`, `input_params`, `data_source`, `actual_bars_fetched`, `start_time`, `end_time`, `data_validation_status` (`'Đủ'` / `'Thiếu'` / `'Rỗng'`), `sliding_steps`, `latency_ms`.
- **Phân loại Ngoại lệ Thông minh (Smart Error Classifier):** Bắt trọn stack trace, giá trị biến cục bộ (sanitized local vars) và ánh xạ mã lỗi chuẩn hóa (`ZERO_DIVISION`, `SLICING_OUT_OF_BOUNDS`, `NAN_VALUE_DETECTED`, `INSUFFICIENT_DATA`, `DATA_NOT_FOUND`, `PYDANTIC_VALIDATION_ERROR`) kèm `reason` và `suggestion` khắc phục.
- **FastAPI Logging Middleware (`FastAPIAuditMiddleware`):** Lớp ASGI Middleware tương thích hoàn toàn với FastAPI / Starlette, tự động sinh/nhận `X-Request-ID`, đo lường `latency_ms` và ghi audit event.
- **Flask Request Hooks (`webui/app.py`):** Tự động gán `g.request_id` cho mọi request và trả về header `X-Request-ID`.

### 2.5. [`kronos/services/calibrate_service.py`](file:///d:/PROJECTS/Kronos/kronos/services/calibrate_service.py) - Động cơ Thích ứng Dữ liệu 3 Cấp độ & Bảo vệ Khung Tuần W1
- **Nhận diện Khung Tuần Linh hoạt (`is_weekly_timeframe`):** Nhận diện các biến thể của khung tuần (`W1`, `1WK`, `W`, `WEEKLY`).
- **Thuật toán Hoạch định Thích ứng 3 Cấp độ (`determine_adaptive_calibration_plan`):**
  - **Kịch bản 1 (Đủ dữ liệu - $N \ge \text{needed}$):** Giữ nguyên tham số mặc định (`ADAPTIVE_MODE = "DEFAULT"`).
  - **Kịch bản 2 (Thiếu dữ liệu nhẹ - $N \ge 150$ trên W1):** Tự động co giãn tham số tối ưu:
    $$W_{\text{adj}} = \max(5, \min(W, 15)), \quad S_{\text{adj}} = \max(5, \lfloor(N \times 0.3) / W_{\text{adj}}\rfloor), \quad L_{\text{adj}} = N - (W_{\text{adj}} \times S_{\text{adj}}) - H - 5$$
    Ghi log audit: `[ADAPTIVE-CALIB] Symbol {symbol} W1 has {N} bars. Scaled down to lookback={L_adj}, windows={W_adj}, step={S_adj}`. Trả về `ADAPTED_SUCCESS` và thông báo rõ ràng cho Agent.
  - **Kịch bản 3 (Dữ liệu quá ít - $N < 150$ trên W1):** Không ép mô hình chạy, trả về **HTTP 200** với status `INSUFFICIENT_DATA`, `min_required: 150`, và `recommendation` chuyển sang khung D1.
- **Bảo vệ Toán học & An toàn Runtime:**
  - Bổ sung $\epsilon = 10^{-7}$ chống `ZeroDivisionError` và clip tỷ lệ tương đối trong $[-10.0, 10.0]$.
  - Quét và sanitize toàn bộ mảng `delta_actuals`, `delta_preds`, `calibrated_arr` qua `np.nan_to_num()`.
  - Giới hạn thời gian chạy tối đa 30 giây (`timeout_seconds = 30.0`), tự động ngắt sớm và gắn cờ `partial_calibration = True`.

### 2.6. [`kronos/services/forecast_service.py`](file:///d:/PROJECTS/Kronos/kronos/services/forecast_service.py) - Dịch vụ Dự báo & Quản trị Bộ nhớ PyTorch
- **Giải phóng Bộ nhớ Chủ động (`release_memory`):** Thực thi thu dọn rác `gc.collect()` và xả bộ đệm CUDA `torch.cuda.empty_cache()` sau mỗi lượt chạy TimesFM, triệt tiêu nguy cơ rò rỉ RAM và VRAM.
- **Context Manager & Decorator An toàn (`managed_inference_memory`, `manage_memory`):** Tự động bọc logic suy luận trong khối `finally: release_memory()`, đảm bảo tài nguyên luôn được giải phóng ngay cả khi xảy ra lỗi ngoại lệ.
- **Cách ly Biến Tensor Cục bộ:** Toàn bộ tensor trung gian sinh ra trong quá trình inference đều được hủy (`del`) ngay lập tức, không lưu trữ tensor trong biến toàn cục.
- **Tính toán Chỉ số Tín hiệu Định lượng (`compute_signal_metrics`):** Chuẩn hóa Linear Regression Slope $S$, Uncertainty Sigma $\sigma$, SNR, quyết định lệnh (`BUY`/`SELL`/`HOLD`), và các mức dừng lỗ/chốt lời động (SL/TP).

---

## 3. Danh mục API Endpoints

| Phương thức | Đường dẫn Endpoint | Mục đích & Mô tả | Đối tượng Sử dụng |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/calibrate/check` | Kiểm tra profile hiệu chỉnh có tồn tại không, tính `days_ago` và cờ quá hạn `is_outdated` ($\ge 2$ ngày). | Telegram Bot / TradingAgents |
| `POST` | `/api/calibrate/run` | Nạp nến động (MT5 + yfinance fallback), tự co giãn cửa sổ (`actual_windows`), chạy Walk-Forward và xuất file profile. Trả về mã **HTTP 422** rõ ràng nếu không lấy được nến cho symbol. Hỗ trợ chạy đồng bộ (`sync: true` hoặc mặc định headless) hoặc bất đồng bộ (`async: true` cho WebUI). | Telegram Bot / WebUI / Scheduler |
| `POST` | `/api/forecast/signal` | Kéo nến chuẩn hóa (MT5 + yfinance), tự động áp hồ sơ calibration tương ứng ($\mu$ và $k$), tính Slope, SNR, phân loại lệnh và trả về SL/TP động. Trả về **HTTP 422** nếu không lấy được nến. | External AI Agents / Webhook |
| `POST` | `/api/mt5/fetch_candles` | Endpoint đồng bộ dữ liệu nến (hỗ trợ MT5 và tự động fallback sang yfinance khi nạp Cổ phiếu Mỹ). | WebUI Live Data Sync |
| `GET` | `/api/mt5/symbols` | Quét và phân loại danh sách mã tài sản từ MT5 (Metals, Forex, Crypto, Indices...). | WebUI Asset Explorer |
| `POST` | `/api/predict` | Chạy dự báo trực tiếp cho WebUI (hỗ trợ cả chế độ Live Tương lai và Đối chiếu Backtest). | WebUI Forecast Panel |
| `GET` | `/api/calibrate/status` | Thăm dò tiến độ chạy Walk-Forward (progress %, bước hiện tại, ETA giây). | WebUI Polling |
| `GET` | `/api/calibrate/profile` | Tải nội dung profile JSON đã lưu theo cặp tiền và khung thời gian. | UI & External Tools |
| `POST` | `/api/load-model` | Chuyển đổi giữa TimesFM 2.0 (500M) và TimesFM 1.0 (200M). | Control Panel |
| `GET` | `/api/model-status` | Kiểm tra trạng thái nạp và thông số của TimesFM trong RAM. | Health Check |

---

## 4. Sơ đồ Tương tác Dữ liệu (Data Flow Architecture)

```mermaid
flowchart TD
    subgraph S1["1. Nguồn Dữ liệu Thị trường Kép"]
        MT5_Term["MetaTrader 5 Terminal\n(Forex, Vàng, Crypto)"]
        YF_API["Yahoo Finance API (yfinance)\n(Cổ phiếu Mỹ: AAPL, NVDA, MSFT...)"]
    end

    subgraph S2["2. Dual-Source Data Engine (webui/data_engine.py)"]
        CandidateGen["Broker Candidate Matcher\n[sym, #sym, sym.us, symm, sym_i]"]
        MT5_Check{"MT5 Symbol & >= 100 nến?"}
        YF_Fetch["fetch_yfinance_candles()\n- Timezone: tz_localize(None)\n- Clean ticker: clean_ticker_for_yfinance()"]
        DataNorm["Standardize Columns\n['time', 'open', 'high', 'low', 'close', 'tick_volume']"]
        CSVCache[("Local CSV Cache\ndata/{SYM}_{TF}_{N}.csv")]
        
        MT5_Term --> CandidateGen
        CandidateGen --> MT5_Check
        MT5_Check -- Có --> DataNorm
        MT5_Check -- Không/Thiếu --> YF_API
        YF_API --> YF_Fetch
        YF_Fetch --> DataNorm
        DataNorm --> CSVCache
    end

    subgraph S3["3. Động cơ Dự báo & Hiệu chỉnh"]
        TimesFM["Google TimesFM 2.0\n(500M Parameters Checkpoint)\nContext Length = 1024"]
        Calibrator["WalkForwardCalibrator\n(webui/calibration.py)\n- Batched Inference (Batch=10)\n- Systematic Bias (mu)\n- Slope Gain (k) via OLS"]
        Profiles[("Profiles Registry\ndata/profiles/calib_*.json")]
        
        DataNorm -->|OHLCV Closes| Calibrator
        Calibrator -->|Batch Histories| TimesFM
        TimesFM -->|Batch Predicted Closes| Calibrator
        Calibrator -->|Export Parameters| Profiles
    end

    subgraph S4["4. Signal Engine & Phân phối Đầu ra"]
        SignalCalc["Signal Engine\n- Linear Regression Slope (S)\n- Uncertainty Sigma\n- Signal-to-Noise Ratio (SNR)\n- Dynamic SL/TP (RRR = 1.4)"]
        
        API_Check["POST /api/calibrate/check\n(Kiểm tra hạn profile)"]
        API_Run["POST /api/calibrate/run\n(Headless Walk-Forward, HTTP 422 if no candles)"]
        API_Signal["POST /api/forecast/signal\n(Tín hiệu giao dịch Agent)"]
        WebUI_Dash["WebUI Pro Dashboard\n(Plotly Canvas Port 7070)"]
        
        Profiles --> SignalCalc
        TimesFM --> SignalCalc
        DataNorm --> SignalCalc
        
        Profiles -.-> API_Check
        Calibrator -.-> API_Run
        SignalCalc --> API_Signal
        SignalCalc --> WebUI_Dash
    end

    classDef client fill:#e0f2fe,stroke:#0284c7,stroke-width:2px;
    classDef core fill:#fef3c7,stroke:#d97706,stroke-width:2px;
    classDef model fill:#ede9fe,stroke:#7c3aed,stroke-width:2px;
    classDef storage fill:#dcfce7,stroke:#16a34a,stroke-width:2px;

    class MT5_Term,YF_API client;
    class CandidateGen,MT5_Check,YF_Fetch,DataNorm,SignalCalc core;
    class TimesFM,Calibrator model;
    class CSVCache,Profiles storage;
```

---

## 5. Quy chuẩn Đặt tên File Hồ sơ Hiệu chỉnh

Mỗi file trong `data/profiles/` tuân thủ quy ước định danh cấu hình toàn phần:
```text
data/profiles/calib_{SYMBOL}_{TIMEFRAME}_L{LOOKBACK}_H{HORIZON}_S{STEP}_W{WINDOWS}.json
```
- **Ví dụ thực tế:**
  - `data/profiles/calib_BTCUSD_H4_L1024_H15_S20_W50.json`: Hiệu chỉnh cặp Bitcoin khung 4 giờ, ngữ cảnh 1024 nến, dự phóng 15 nến, trượt 20 nến, tối đa 50 cửa sổ kiểm thử.
  - `data/profiles/calib_AAPL_H1_L1024_H10_S20_W50.json`: Hiệu chỉnh Cổ phiếu Apple khung 1 giờ nạp từ yfinance.
  - `data/profiles/calib_XAUUSD_M15_L1024_H15_S20_W50.json`: Hiệu chỉnh Vàng khung 15 phút.
  - `data/profiles/calib_{SYMBOL}_{TIMEFRAME}_latest.json`: Liên kết tượng trưng (Symlink/Copy) luôn trỏ tới phiên bản hiệu chỉnh mới nhất của cặp tiền.

---

## 6. Trạng thái Theo dõi Mã nguồn của Git & Bộ lọc `.gitignore`

Hệ thống quản lý phiên bản Git được cấu hình theo nguyên tắc chuẩn mực cho dự án Machine Learning & Trading:

| Phân loại | Trạng thái Git | Chi tiết Quy tắc Loại trừ trong `.gitignore` | Mục đích & Lý do |
| :--- | :---: | :--- | :--- |
| **Mã nguồn Backend** | `Tracked` | `kronos/services/audit_logger.py`, `kronos/services/calibrate_service.py`, `kronos/services/forecast_service.py`, `webui/app.py`, `webui/data_engine.py`, `webui/calibration.py`, `webui/calibrate_service.py`, `webui/forecast_service.py`, `webui/audit_logger.py` | Core audit tracing, 3-tier calibration engine, forecast service, memory management, Flask server & OLS |
| **Giao diện & Assets** | `Tracked` | `webui/templates/index.html` | Bảng điều khiển Trading Pro & Plotly Chart |
| **Test Suite** | `Tracked` | `tests/*.py` (`test_adaptive_calibration.py`, `test_audit_logger.py`, `test_data_fetch.py`, `test_calibration.py`, `test_headless_flow.py`...) | Toàn bộ bài kiểm thử tự động (**53/53 tests PASS 100%**) |
| **Tài liệu Neo Tri thức** | `Tracked` | `CODE_MAP.md`, `SYSTEM_MANUAL.md`, `CHECKPOINT_ANCHOR.md` | Neo ngữ cảnh kiến trúc hệ thống |
| **Cấu trúc Thư mục Data & Logs** | `Tracked` | `data/profiles/.gitkeep`, `data/calibration/.gitkeep`, `logs/.gitkeep` | Giữ khung thư mục data và logs trên repo |
| **Nhật ký Audit Log** | `Ignored` | `logs/*.log`, `*.log` | File log sinh động trong quá trình chạy runtime, tự động xoay vòng |
| **Dữ liệu Nến MT5 & yfinance** | `Ignored` | `data/*.csv`, `data/*.parquet`, `data/*.feather` | Tránh đẩy file nến nặng hàng trăm MB lên git |
| **Hồ sơ JSON Hiệu chỉnh** | `Ignored` | `data/profiles/*.json`, `data/calibration/*.json` | File metadata sinh tự động khi chạy runtime |
| **Trọng số & Checkpoint AI** | `Ignored` | `*.ckpt`, `*.pt`, `*.bin`, `*.safetensors`, `checkpoints/` | Tải động qua Hugging Face Hub, không lưu git |
| **Môi trường & Bí mật** | `Ignored` | `.venv/`, `venv/`, `.env*`, `*.key`, `*.pem` | Bảo mật thông tin xác thực và tách biệt môi trường ảo |
| **Cache & Bytecode** | `Ignored` | `__pycache__/`, `*.py[cod]`, `.pytest_cache/` | File biên dịch tạm thời của Python/Pytest |
