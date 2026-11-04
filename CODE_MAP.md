# 🗺️ BẢN ĐỒ KIẾN TRÚC MÃ NGUỒN (CODE MAP) - KRONOS BACKEND

Bản tài liệu neo ngữ cảnh kiến trúc hệ thống backend **Kronos Time-Series Forecasting Platform**, sử dụng nền tảng mô hình nền tảng **Google TimesFM 2.0 (500M)** kết hợp cầu nối trực tiếp dữ liệu **MetaTrader 5 (MT5)** và động cơ tự động hiệu chỉnh sai số **Walk-Forward Calibration**.

---

## 1. Cấu trúc Thư mục Toàn dự án

```text
d:\PROJECTS\Kronos\
├── CODE_MAP.md                      # Bản đồ kiến trúc mã nguồn & danh mục API (File này)
├── SYSTEM_MANUAL.md                 # Sổ tay thông số kỹ thuật & thuật toán định lượng
├── CHECKPOINT_ANCHOR.md             # Báo cáo mốc kiểm soát, trạng thái & kế hoạch TO-DO
│
├── webui/                           # Backend Flask Core & Giao diện Điều khiển
│   ├── app.py                       # HTTP Flask Server (Port 7070), Quản lý Session MT5, Signal API
│   ├── calibration.py               # Engine Walk-Forward Rolling Backtesting & Hiệu chỉnh sai số (mu, k)
│   ├── run.py                       # CLI Runner & Entry point
│   ├── templates/
│   │   └── index.html               # Frontend HTML5/JS Dashboard (Plotly, Full-screen Fluid Layout)
│   └── prediction_results/          # Bộ nhớ đệm kết quả dự báo cục bộ
│
├── data/                            # Kho Dữ liệu & Hồ sơ Hiệu chỉnh
│   ├── profiles/                    # Metadata profiles (.json) lưu tham số Bias (mu), Gain (k), Metrics
│   │   ├── calib_{SYM}_{TF}_L{L}_H{H}_S{S}_W{W}.json  # Hồ sơ hiệu chỉnh chuẩn hóa
│   │   └── calib_{SYM}_{TF}_latest.json               # Alias truy vấn nhanh cho Agent
│   ├── calibration/                 # Thư mục mirror hồ sơ hiệu chỉnh (tương thích ngược)
│   └── *.csv                        # Bộ nhớ đệm nến OHLCV xuất từ MT5 Terminal
│
├── tests/                           # Hệ thống Kiểm thử Tự động (Pytest)
│   ├── test_calibration.py          # Unit tests: Thuật toán Walk-Forward, OLS, Phân vị lỗi
│   ├── test_headless_flow.py        # Integration tests: Check profile, Run calibration, Signal API
│   └── ...                          # Các kiểm thử phụ trợ khác
│
├── model/                           # Thư mục mô hình Kronos Foundation gốc (Legacy)
└── requirements.txt                 # Khai báo phụ thuộc Python (TimesFM, MT5, Flask, Plotly...)
```

---

## 2. Chi tiết Các Thành phần Trọng tâm

### 2.1. [`webui/app.py`](file:///d:/PROJECTS/Kronos/webui/app.py) - Dịch vụ Trung tâm (Port 7070)
- **Khởi tạo & Quản lý Mô hình:** Tải checkpoint PyTorch chính thức `google/timesfm-2.0-500m-pytorch` với ngữ cảnh mở rộng `context_len=1024`, `horizon_len=128`, chạy trên `cpu` (hoặc CUDA tự động nếu khả dụng).
- **Session Manager MT5 (`MT5SessionManager`):** Duy trì kết nối socket liên tục (Persistent IPC) tới MetaTrader 5 Terminal bằng khóa tương hỗ `threading.RLock()`, ngăn chặn việc đóng mở session liên tục gây nghẽn terminal.
- **Phân giải Ký hiệu Broker (`resolve_mt5_symbol`):** Tự động phát hiện và ánh xạ symbol người dùng nhập (e.g. `XAUUSD`, `BTCUSD`) sang tên tương thích với tài khoản broker (e.g. `XAUUSDm`, `BTCUSD.raw`, `XAUUSD+`).
- **Data Engine Đồng nhất (`fetch_mt5_candles_unified`):** Tái sử dụng chung một pipeline nạp nến cho cả WebUI, API Telegram Bot và Calibration Engine:
  - Tự động gọi `mt5.symbol_select(sym, True)`.
  - Cơ chế thử lại (retry 2 lần với `time.sleep(0.5)`) khi dữ liệu nến chưa sẵn sàng.
  - Xử lý DataFrame: ánh xạ `tick_volume -> volume`, lọc bỏ nến trùng lặp (`drop_duplicates`), ép kiểu số an toàn và lưu cache `.csv`.
- **Cơ chế Co giãn Cửa sổ (Adaptive Windows):** Tự động tính toán số cửa sổ khả dụng khi lịch sử nến sàn trả về ngắn hơn yêu cầu, tránh hiện tượng lỗi tràn index mảng.
- **Signal Engine:** Tính toán độ dốc Linear Regression Slope $S$, tỷ số tín hiệu trên nhiễu $\text{SNR}$, quyết định hành động giao dịch (`BUY` / `STRONG_BUY` / `SELL` / `STRONG_SELL` / `HOLD`), và tính mức dừng lỗ/chốt lời động (Dynamic SL/TP) theo tỷ lệ Risk/Reward Ratio 1.4.

### 2.2. [`webui/calibration.py`](file:///d:/PROJECTS/Kronos/webui/calibration.py) - Động cơ Tự động Hiệu chỉnh
- **Lớp `WalkForwardCalibrator`:** Thực hiện trượt rolling-window qua lịch sử nến, đánh giá mức độ tin cậy và sai số giữa đường dự báo của TimesFM so với diễn biến giá thực tế.
- **Suy luận Hàng loạt (Batched Inference):** Hỗ trợ `batch_predictor_fn` với `batch_size=10`, gom nhóm 50 cửa sổ trượt thành 5 forward passes trên CPU, giúp giảm thời gian chạy từ >2 phút xuống còn **~35 giây**.
- **Hệ số Hiệu chỉnh Tuyến tính:**
  - $\mu_{\text{bias}}$ (Systematic Bias): Đo lường thiên lệch dự báo (đoán già hay đoán non).
  - $k$ (Dynamic Slope Gain): Hệ số hồi quy OLS co giãn biên độ dao động, giới hạn an toàn trong khoảng $[0.1, 3.5]$.
  - Dải biên phân vị thực nghiệm ($p_{05}, p_{95}$): Dùng xây dựng dải tin cậy 90% (Empirical Quantile Bounds).
- **Quản lý Profile Metadata:** Lưu trữ và nạp thông số hiệu chỉnh theo chuẩn JSON vào `data/profiles/`.

---

## 3. Danh mục API Endpoints

| Phương thức | Đường dẫn Endpoint | Mục đích & Mô tả | Đối tượng Sử dụng |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/calibrate/check` | Kiểm tra profile hiệu chỉnh có tồn tại không, tính `days_ago` và cờ quá hạn `is_outdated` ($\ge 2$ ngày). | Telegram Bot / TradingAgents |
| `POST` | `/api/calibrate/run` | Nạp nến MT5 động, tự co giãn cửa sổ (`actual_windows`), chạy Walk-Forward và xuất file profile. Hỗ trợ chạy đồng bộ (`sync: true` hoặc mặc định headless) hoặc bất đồng bộ (`async: true` cho WebUI). | Telegram Bot / WebUI / Scheduler |
| `POST` | `/api/forecast/signal` | Kéo nến MT5 mới nhất, tự động áp hồ sơ calibration tương ứng ($\mu$ và $k$), tính Slope, SNR, phân loại lệnh và trả về SL/TP động. | External AI Agents / Webhook |
| `POST` | `/api/mt5/fetch_candles` | Endpoint đồng bộ dữ liệu nến trực tiếp từ MT5 Terminal về bộ nhớ đệm và giao diện. | WebUI Live Data Sync |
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
    subgraph S1["1. Nguồn Dữ liệu Thị trường"]
        MT5_Term["MetaTrader 5 Terminal\n(IC Markets Global)"]
        MT5_Py["MT5 Python Client API\n(copy_rates_from_pos)"]
        MT5_Term -->|IPC Socket| MT5_Py
    end

    subgraph S2["2. Data Engine Đồng nhất (webui/app.py)"]
        SessionMgr["MT5SessionManager\n(Thread-Safe RLock)"]
        Resolver["resolve_mt5_symbol()\n(XAUUSD -> XAUUSDm)"]
        TFNormalizer["normalize_timeframe()\n('m15' -> 'M15', Enum 15)"]
        UnifiedFetch["fetch_mt5_candles_unified()\n- Retry logic (2 lần)\n- df['volume'] = tick_volume\n- Sort time, Drop duplicates"]
        CSVCache[("Local CSV Cache\ndata/{SYM}_{TF}_{N}.csv")]
        
        MT5_Py --> SessionMgr
        SessionMgr --> Resolver
        Resolver --> TFNormalizer
        TFNormalizer --> UnifiedFetch
        UnifiedFetch --> CSVCache
    end

    subgraph S3["3. Động cơ Dự báo & Hiệu chỉnh"]
        TimesFM["Google TimesFM 2.0\n(500M Parameters Checkpoint)\nContext Length = 1024"]
        Calibrator["WalkForwardCalibrator\n(webui/calibration.py)\n- Batched Inference (Batch=10)\n- Systematic Bias (mu)\n- Slope Gain (k) via OLS"]
        Profiles[("Profiles Registry\ndata/profiles/calib_*.json")]
        
        UnifiedFetch -->|OHLCV Closes| Calibrator
        Calibrator -->|Batch Histories| TimesFM
        TimesFM -->|Batch Predicted Closes| Calibrator
        Calibrator -->|Export Parameters| Profiles
    end

    subgraph S4["4. Signal Engine & Phân phối Đầu ra"]
        SignalCalc["Signal Engine\n- Linear Regression Slope (S)\n- Uncertainty Sigma\n- Signal-to-Noise Ratio (SNR)\n- Dynamic SL/TP (RRR = 1.4)"]
        
        API_Check["POST /api/calibrate/check\n(Kiểm tra hạn profile)"]
        API_Run["POST /api/calibrate/run\n(Headless Walk-Forward)"]
        API_Signal["POST /api/forecast/signal\n(Tín hiệu giao dịch Agent)"]
        WebUI_Dash["WebUI Pro Dashboard\n(Plotly Canvas Port 7070)"]
        
        Profiles --> SignalCalc
        TimesFM --> SignalCalc
        UnifiedFetch --> SignalCalc
        
        Profiles -.-> API_Check
        Calibrator -.-> API_Run
        SignalCalc --> API_Signal
        SignalCalc --> WebUI_Dash
    end

    classDef client fill:#e0f2fe,stroke:#0284c7,stroke-width:2px;
    classDef core fill:#fef3c7,stroke:#d97706,stroke-width:2px;
    classDef model fill:#ede9fe,stroke:#7c3aed,stroke-width:2px;
    classDef storage fill:#dcfce7,stroke:#16a34a,stroke-width:2px;

    class MT5_Term,MT5_Py client;
    class SessionMgr,Resolver,TFNormalizer,UnifiedFetch,SignalCalc core;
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
  - `data/profiles/calib_XAUUSD_M15_L1024_H15_S20_W50.json`: Hiệu chỉnh Vàng khung 15 phút.
  - `data/profiles/calib_{SYMBOL}_{TIMEFRAME}_latest.json`: Liên kết tượng trưng (Symlink/Copy) luôn trỏ tới phiên bản hiệu chỉnh mới nhất của cặp tiền.

---

## 6. Trạng thái Theo dõi Mã nguồn của Git & Bộ lọc `.gitignore`

Hệ thống quản lý phiên bản Git được cấu hình theo nguyên tắc chuẩn mực cho dự án Machine Learning & Trading:

| Phân loại | Trạng thái Git | Chi tiết Quy tắc Loại trừ trong `.gitignore` | Mục đích & Lý do |
| :--- | :---: | :--- | :--- |
| **Mã nguồn Backend** | `Tracked` | `webui/app.py`, `webui/calibration.py`, `webui/run.py` | Mã nguồn điều khiển Flask & thuật toán OLS |
| **Giao diện & Assets** | `Tracked` | `webui/templates/index.html` | Bảng điều khiển Trading Pro & Plotly Chart |
| **Test Suite** | `Tracked` | `tests/*.py` (`test_calibration.py`, `test_headless_flow.py`) | Toàn bộ bài kiểm thử tự động (12 tests) |
| **Tài liệu Neo Tri thức** | `Tracked` | `CODE_MAP.md`, `SYSTEM_MANUAL.md`, `CHECKPOINT_ANCHOR.md` | Neo ngữ cảnh kiến trúc hệ thống |
| **Cấu trúc Thư mục Data** | `Tracked` | `data/profiles/.gitkeep`, `data/calibration/.gitkeep` | Giữ khung thư mục data trên repo |
| **Dữ liệu Nến MT5** | `Ignored` | `data/*.csv`, `data/*.parquet`, `data/*.feather` | Tránh đẩy file nến nặng hàng trăm MB lên git |
| **Hồ sơ JSON Hiệu chỉnh** | `Ignored` | `data/profiles/*.json`, `data/calibration/*.json` | File metadata sinh tự động khi chạy runtime |
| **Trọng số & Checkpoint AI** | `Ignored` | `*.ckpt`, `*.pt`, `*.bin`, `*.safetensors`, `checkpoints/` | Tải động qua Hugging Face Hub, không lưu git |
| **Môi trường & Bí mật** | `Ignored` | `.venv/`, `venv/`, `.env*`, `*.key`, `*.pem` | Bảo mật thông tin xác thực và tách biệt môi trường ảo |
| **Cache & Bytecode** | `Ignored` | `__pycache__/`, `*.py[cod]`, `.pytest_cache/` | File biên dịch tạm thời của Python/Pytest |


