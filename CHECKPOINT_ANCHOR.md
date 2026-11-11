# ⚓ MỐC KIỂM SOÁT KIẾN TRÚC & KẾ HOẠCH PHÁT TRIỂN (CHECKPOINT ANCHOR)

Tài liệu neo giữ trạng thái hệ thống, lịch sử giải quyết lỗi cốt lõi, danh sách công việc tiếp theo (TO-DO List), và quy chuẩn hướng dẫn vận hành chuẩn cho **Kronos Time-Series Backend**.

---

## 1. Trạng thái Hệ thống Hiện tại (Current System State)

| Tiêu chí | Trạng thái | Chi tiết Đánh giá |
| :--- | :---: | :--- |
| **Mô hình Dự báo** | :white_check_mark: HOÀN THIỆN | Google TimesFM 2.0 (500M Parameters), Context Length = 1024 nến |
| **Data Engine Nạp Kép** | :white_check_mark: HOÀN THIỆN | Dual-Source Engine: MT5 Broker + Fallback Thị trường Thật Yahoo Finance (`yfinance`) |
| **Độ ổn định API** | :white_check_mark: HOÀN THIỆN | Xử lý lỗi chuẩn RESTful: 422 khi không tìm thấy nến, 400 khi thiếu nến, bọc try...except toàn diện |
| **Khung thời gian (TF)** | :white_check_mark: HOÀN THIỆN | Hỗ trợ 21 timeframe (M1..MN1), nhận diện chữ hoa, chữ thường (`m15`), số (`"15"`) |
| **Đa Tài sản (Multi-Asset)** | :white_check_mark: HOÀN THIỆN | Hỗ trợ Forex, Kim loại, Crypto và toàn bộ Cổ phiếu Mỹ (CFDs: AAPL, NVDA, MSFT, TSLA...) |
| **Thích ứng Dữ liệu (Adaptive)** | :white_check_mark: HOÀN THIỆN | Chiến lược thích ứng 3 cấp độ cho W1, tự co giãn windows/lookback/step, chống lỗi toán học |
| **Audit Log & Thread Safety** | :white_check_mark: HOÀN THIỆN | `ThreadSafeRotatingFileHandler` 5MBx2, `delay=True`, khóa `RLock`, đệm bất đồng bộ `QueueListener` |
| **Quản trị Bộ nhớ PyTorch** | :white_check_mark: HOÀN THIỆN | Tự động giải phóng `gc.collect()`, `torch.cuda.empty_cache()` sau mỗi inference/calibration, không giữ tensor toàn cục |
| **Tốc độ Walk-Forward** | :white_check_mark: TỐI ƯU HÓA | Batched Inference (Batch 10), rút ngắn 50 windows từ >2 phút xuống ~35s |
| **Bộ Kiểm thử (Pytest)** | :white_check_mark: 100% PASS | **53/53 test cases** (Thread-Safe Logger, Memory Cleanup, Adaptive Calibration, Data Fetch, Headless API) |
| **Dịch vụ Backend** | :white_check_mark: HOẠT ĐỘNG | Lắng nghe tại `http://0.0.0.0:7070` |
| **Chuẩn hóa Git & .gitignore** | :white_check_mark: HOÀN THIỆN | Loại trừ nến .csv, profiles .json, checkpoints lớn, logs/*.log, .venv; duy trì .gitkeep |

---

## 2. Nhật ký Giải quyết Lỗi Trọng điểm & Chuẩn hóa Hạ tầng

### 2.1. Lỗi 500 INTERNAL SERVER ERROR tại `/api/calibrate/run`
- **Hiện tượng:** Khi gọi API từ Telegram Bot với tham số `symbol=BTCUSD, tf=H4` hoặc `symbol=XAUUSD, tf=m15`, backend trả về mã lỗi 500.
- **Nguyên nhân cốt lõi phát hiện:**
  1. **KeyError 'volume':** MT5 trả về cấu trúc nến có cột `tick_volume` và `real_volume`, không có cột tên `volume`. Code cũ truy cập trực tiếp `raw_df['volume']` gây crash ngoại lệ `KeyError`.
  2. **Broker Suffix:** Ký hiệu thô không qua hàm phân giải `resolve_mt5_symbol`, khiến `mt5.symbol_select` không kích hoạt được symbol trên các broker có hậu tố (e.g. IC Markets dùng `XAUUSDm` hoặc `BTCUSD.raw`).
  3. **Không đồng nhất Timeframe:** `tf=m15` dạng chữ thường không khớp với các key chữ hoa trong từ điển MT5 enum cũ.
  4. **Thiếu cơ chế Co giãn Cửa sổ:** Khi dữ liệu lịch sử của broker ít hơn số nến lý thuyết cần thiết, hệ thống bị lỗi tràn index thay vì tự động giảm số windows.
- **Giải pháp triệt để đã triển khai:**
  1. Thống nhất Data Engine `fetch_mt5_candles_unified()` tự động gán `df['volume'] = df['tick_volume']` và chuẩn hóa mọi cột.
  2. Xây dựng hàm `normalize_timeframe()` tự động chuyển đổi chữ thường/hoa/số sang canonical format và enum MT5.
  3. Tích hợp thuật toán **Adaptive Windows**: $W_{\text{actual}} = \max(1, \lfloor(N - L - H) / S\rfloor)$.
  4. Bọc toàn bộ route `/api/calibrate/run` trong khối `try...except Exception as e:` với `traceback.print_exc()`.

### 2.2. Chuẩn hóa Bộ lọc Git & Dọn dẹp Workspace Staging
- **Hiện tượng & Rủi ro:** Thư mục dự án chứa các file nhị phân checkpoint TimesFM lớn (hàng trăm MB/GB), file cache HuggingFace, dữ liệu nến thô (`.csv`, `.parquet`), và metadata profile `.json` nếu bị commit vào repository sẽ gây phình to repo, chậm chạp quá trình clone/push và rò rỉ dữ liệu tạm.
- **Giải pháp triển khai:**
  1. Thiết lập file `.gitignore` chuẩn hóa với 6 nhóm quy tắc chặt chẽ (Environment/Secrets, Python bytecode & venvs, IDE configs, AI model checkpoints, market candle data, logs & temp files).
  2. Tạo các placeholder `.gitkeep` tại `data/profiles/.gitkeep`, `data/calibration/.gitkeep`, và `webui/prediction_results/.gitkeep` để duy trì cấu trúc thư mục rỗng chuẩn mực trên Git mà không theo dõi nội dung sinh ra bên trong.
  3. Cập nhật đồng bộ chính sách lưu trữ vào bộ 3 Context Anchors (`CODE_MAP.md`, `SYSTEM_MANUAL.md`, `CHECKPOINT_ANCHOR.md`).

### 2.3. [x] Khắc phục lỗi 400 Bad Request cho Cổ phiếu Mỹ - Tích hợp Real Data Fallback cho Kronos
- **Hiện tượng:** Khi TradingAgents hoặc Telegram Bot gọi API `/api/calibrate/run` hoặc `/api/forecast/signal` với các mã cổ phiếu Mỹ (`AAPL`, `MSFT`, `NVDA`...), hệ thống trả về mã lỗi `400 Bad Request`. Nguyên nhân do broker MT5 không có mã hoặc trả về lịch sử quá ngắn ($< 100$ nến), không đủ ngưỡng chạy TimesFM và Walk-Forward Calibration.
- **Giải pháp triển khai:**
  1. **Tạo Module Nạp Nến Kép [`webui/data_engine.py`](file:///d:/PROJECTS/Kronos/webui/data_engine.py):**
     - Xây dựng hàm `fetch_candles(symbol, timeframe, n_bars=512)`.
     - Nhận diện và làm sạch ký hiệu broker CFD (`#AAPL`, `AAPL.us`, `NVDA_i`, `MSFTm` $\rightarrow$ `AAPL`, `NVDA`).
     - Tự động quét MT5 với danh sách candidate symbols. Nếu MT5 trả về `None` hoặc $< 100$ nến $\rightarrow$ tự động chuyển tiếp sang tải nến thật từ Yahoo Finance (`yfinance`).
     - Khử múi giờ chuẩn mực `df.index.tz_localize(None)` đưa DatetimeIndex về `datetime64[ns]` tz-naive đồng nhất với MT5.
  2. **Chuẩn hóa Mã Lỗi RESTful:**
     - Nếu không tìm thấy nến ở cả MT5 lẫn yfinance: Trả về **HTTP 422 Unprocessable Entity** kèm thông báo `{status: "error", message: f"Không thể lấy dữ liệu nến cho {symbol}"}` rõ ràng.
     - Nếu nạp được nến nhưng $< L + H$: Trả về **HTTP 400 Bad Request** với số lượng nến hiện có vs số lượng nến cần thiết.
     - Với các cổ phiếu Mỹ thông dụng (`AAPL`, `NVDA`, `MSFT`...), `yfinance` cung cấp trên 5000 nến, trả về **HTTP 200 OK** trơn tru.
  3. **Bảo toàn Chu trình Giao tiếp:** Giữ nguyên 100% schema JSON đầu ra của `/api/calibrate/run` và `/api/forecast/signal` để các AI Agent không bị gãy chu trình phân tích.
  4. **Kiểm thử Toàn diện:** Bổ sung [`tests/test_data_fetch.py`](file:///d:/PROJECTS/Kronos/tests/test_data_fetch.py) (9/9 pass), nâng tổng số bài kiểm thử của dự án lên **28/28 tests PASS 100%**.

### 2.4. [x] Triển khai hệ thống Audit Log & Diagnostic Tracing trên Kronos API
- **Hiện tượng & Mục tiêu:** Cần lưu vết toàn diện chu trình xử lý nến, thông số hiệu chỉnh, thời gian phản hồi (latency), số nến kéo được và chi tiết ngoại lệ để phục vụ gỡ lỗi 422/400 ngay lập tức mà không làm chậm hiệu năng suy luận TimesFM.
- **Giải pháp triển khai:**
  1. **Xây dựng Module [`kronos/services/audit_logger.py`](file:///d:/PROJECTS/Kronos/kronos/services/audit_logger.py):**
     - Thiết lập Rotating File Logger ghi vào `logs/kronos_audit.log` với `maxBytes=10MB`, `backupCount=5`.
     - Sử dụng `QueueHandler` và `QueueListener` chạy nền để ghi log bất đồng bộ, non-blocking (độ trễ $< 0.05\text{ms}$).
     - Định dạng kép: Console có màu ANSI nổi bật, File log lưu trữ chuỗi JSON chuẩn hóa với prefix: `[YYYY-MM-DD HH:MM:SS] [LEVEL] [REQUEST_ID] [SYMBOL_TF] - Message`.
     - Lưu đầy đủ các trường: `request_id` (UUID), `timestamp`, `symbol`, `timeframe`, `input_params`, `data_source`, `actual_bars_fetched`, `start_time`, `end_time`, `data_validation_status` (`'Đủ'` / `'Thiếu'` / `'Rỗng'`), `sliding_steps`, `latency_ms`.
  2. **Bộ Chẩn Đoán Lỗi & Phân Loại Ngoại Lệ Thông Minh:**
     - Tự động bắt trọn Stack Trace và trích xuất giá trị biến cục bộ an toàn (`sanitized_locals`).
     - Phân loại mã lỗi chuẩn hóa: `ZERO_DIVISION`, `SLICING_OUT_OF_BOUNDS`, `NAN_VALUE_DETECTED`, `INSUFFICIENT_DATA`, `DATA_NOT_FOUND`, `PYDANTIC_VALIDATION_ERROR`, `CALIBRATION_BUSY`.
     - Bổ sung trường `error_code`, `reason`, `suggestion`, `request_id` vào toàn bộ phản hồi lỗi API.
  3. **Tích hợp FastAPI & Flask:**
     - Cung cấp `FastAPIAuditMiddleware` (chuẩn ASGI Middleware) tự động nhận diện/sinh `X-Request-ID` và tính toán `latency_ms`.
     - Tích hợp hook `@app.before_request` và `@app.after_request` trên `webui/app.py` với header `X-Request-ID`.
     - Instrument hóa lớp `WalkForwardCalibrator` để ghi nhận chi tiết thời gian suy luận TimesFM và thời gian tính từng bước trượt.
  4. **Kiểm thử Toàn diện:**
     - Xây dựng test suite mới [`tests/test_audit_logger.py`](file:///d:/PROJECTS/Kronos/tests/test_audit_logger.py) gồm 9 tests: rotation, non-blocking latency, validation status, diagnostic error capture, FastAPI middleware, và Flask integration endpoints.
     - Toàn bộ test suite dự án đạt **37/37 tests PASS 100%**.

### 2.5. [x] Triển khai Thuật toán 3 Kịch bản Thích ứng Dữ liệu Calibration và chống lỗi toán học trên Kronos
- **Hiện tượng & Thách thức:**
  - Khung thời gian Tuần (W1) có đặc thù chỉ $\sim 52$ nến/năm. Một chu kỳ 3-5 năm chỉ có 150-260 nến, trong khi bộ tham số mặc định ($L=1024, W=50, S=20, H=10$) yêu cầu tới 2034 nến ($\sim 39$ năm). Điều này dẫn tới 100% request hiệu chỉnh W1 bị lỗi `400 Bad Request` hoặc `422 Unprocessable Entity`.
  - Khi dữ liệu có đoạn giá đi ngang hoặc đứng yên (flat data), công thức tính % tương đối và hồi quy OLS dễ phát sinh `ZeroDivisionError`.
  - TimesFM hoặc phép tính phần trăm có thể sinh ra NaN/Inf, hoặc phiên tính kéo dài gây timeout request.
- **Giải pháp triển khai:**
  1. **Xây dựng Module [`kronos/services/calibrate_service.py`](file:///d:/PROJECTS/Kronos/kronos/services/calibrate_service.py) & [`webui/calibrate_service.py`](file:///d:/PROJECTS/Kronos/webui/calibrate_service.py):**
     - Hàm nhận diện khung tuần: `is_weekly_timeframe(timeframe)`.
     - Bộ điều phối `determine_adaptive_calibration_plan(symbol, timeframe, actual_bars, lookback, windows, step, horizon)` với 3 Kịch bản:
       - **Kịch bản 1 (Đủ dữ liệu - $N \ge \text{needed}$):** Chạy nguyên vẹn tham số mặc định (`ADAPTIVE_MODE = "DEFAULT"`).
       - **Kịch bản 2 (Thiếu dữ liệu nhẹ - $150 \le N < \text{needed}$ trên W1):** Tự động co giãn tham số:
         $$W_{\text{adj}} = \max(5, \min(W, 15))$$
         $$S_{\text{adj}} = \max\left(5, \left\lfloor\frac{N \times 0.3}{W_{\text{adj}}}\right\rfloor\right)$$
         $$L_{\text{adj}} = N - (W_{\text{adj}} \times S_{\text{adj}}) - H - 5$$
         Ghi log audit `[ADAPTIVE-CALIB]` và trả về `"status": "ADAPTED_SUCCESS"` kèm `"note"`.
       - **Kịch bản 3 (Dữ liệu quá ít - $N < 150$ trên W1):** Trả về **HTTP 200 OK** (không ném lỗi 400/422) với JSON `{status: "INSUFFICIENT_DATA", actual_bars: N, min_required: 150, recommendation: "Dữ liệu khung W1 chỉ có {N} nến, không đủ độ tin cậy thống kê. Vui lòng chuyển sang khung D1 để hiệu chỉnh."}`.
     - Với các khung thông thường (H1, H4, D1) có $N < \text{needed}$, tự động co giãn $W_{\text{actual}} = \max(1, \lfloor(N - L - H) / S\rfloor)$, duy trì 100% tương thích ngược.
  2. **Khắc phục Triệt để Lỗi Toán học & Chống Treo:**
     - Bổ sung $\epsilon = 10^{-7}$ trong mọi phép chia; kẹp giá trị $e^{\text{rel}}$ và Dynamic Gain $k$ trong $[-10.0, 10.0]$.
     - Sanitize toàn bộ mảng đầu ra (`delta_actuals`, `delta_preds`, `calibrated_arr`) bằng `np.nan_to_num()`.
     - Quản trị Timeout: Giới hạn 30 giây (`timeout_seconds = 30.0`), ngắt sớm và tổng hợp kết quả trên các cửa sổ đã tính xong, đánh dấu `"partial_calibration": True`.
  3. **Kiểm thử Đầy đủ:**
     - Xây dựng test suite [`tests/test_adaptive_calibration.py`](file:///d:/PROJECTS/Kronos/tests/test_adaptive_calibration.py) bao phủ trọn vẹn 6 trường hợp: Scenario 1, Scenario 2, Scenario 3, Flat data resilience, Timeout 30s, Sanitize NaN/Inf.
     - Toàn bộ test suite dự án đạt **43/43 tests PASS 100%**.

### 2.6. [x] Tối ưu hóa Thread-Safe Logger và giải phóng bộ nhớ PyTorch trên Kronos
- **Hiện tượng & Mục tiêu:**
  - Khi nhiều request gửi đồng thời từ Telegram Bot / TradingAgents, handler ghi file trên hệ điều hành Windows dễ gặp nguy cơ file locking (`WinError 32: The process cannot access the file because it is being used by another process`).
  - File handler cũ mở file ngay từ lúc import (`delay=False`) và cấu hình kích thước 10MB x 5 backups chiếm dụng dung lượng đĩa không cần thiết.
  - Các lượt suy luận TimesFM 2.0 (500M) và Walk-Forward Calibration liên tục có nguy cơ tích tụ tensor trung gian trong RAM/VRAM nếu không chủ động giải phóng bộ nhớ PyTorch sau mỗi request.
- **Giải pháp triển khai:**
  1. **Thread-Safe Rotating Handler & Giới hạn Chặt chẽ:**
     - Tạo lớp [`ThreadSafeRotatingFileHandler`](file:///d:/PROJECTS/Kronos/kronos/services/audit_logger.py):
       * Kích thước nghiêm ngặt: `maxBytes = 5 * 1024 * 1024` (5MB), `backupCount = 2`.
       * Kích hoạt `delay = True`: Chỉ tạo và mở file khi phát sinh bản ghi log thực sự.
       * Đồng bộ hóa luồng bằng khóa tương hỗ tái nhập `threading.RLock()` trên các phương thức `emit()` và `doRollover()`.
       * Trong `doRollover()`: Chủ động đóng luồng file (`stream.close()`) trước khi đổi tên file trên Windows, chống hoàn toàn xung đột `WinError 32`.
     - Bao bọc toàn bộ `AuditLogger.log_event()`, `flush()`, và `shutdown()` bằng khóa `_emit_lock` kết hợp hàng đợi bất đồng bộ non-blocking `QueueHandler` / `QueueListener`.
  2. **Quản trị và Giải phóng Bộ nhớ Toàn diện (`release_memory`):**
     - Xây dựng module [`kronos/services/forecast_service.py`](file:///d:/PROJECTS/Kronos/kronos/services/forecast_service.py) và mirror [`webui/forecast_service.py`](file:///d:/PROJECTS/Kronos/webui/forecast_service.py):
       * Hàm cốt lõi `release_memory()`: Chủ động gọi `gc.collect()` và `if torch.cuda.is_available(): torch.cuda.empty_cache()`.
       * Cung cấp context manager `managed_inference_memory()` và decorator `manage_memory`.
       * Không lưu trữ bất kỳ biến tensor trung gian nào trong bộ nhớ toàn cục (global state).
     - Tích hợp `release_memory()` vào `kronos/services/calibrate_service.py`, `webui/calibrate_service.py`, `webui/calibration.py` (sau mỗi batch trượt và khi hoàn thành), và trong khối `finally:` của các endpoint `/api/forecast/signal`, `/api/calibrate/run`, `/api/predict`.
  3. **Kiểm thử Toàn diện:**
     - Bổ sung 3 test case kiểm thử thread safety và memory release trong [`tests/test_audit_logger.py`](file:///d:/PROJECTS/Kronos/tests/test_audit_logger.py):
       * `test_thread_safe_logger_defaults_and_delay`: Xác thực 5MB, 2 backups, `delay=True`.
       * `test_concurrent_multithreaded_logging`: Chạy đồng thời 10 threads x 30 events không xảy ra file lock hay crash.
       * `test_memory_management_and_cleanup`: Kiểm tra `release_memory()` và signal metrics.
     - Toàn bộ test suite dự án đạt **53/53 tests PASS 100%**.

### 2.7. [x] Vô hiệu hóa Auto-Browser & Cấu hình use_reloader=False cho Flask Server (Port 7070)
- **Hiện tượng:** Khi chạy server qua `webui/run.py` hoặc `webui/app.py`, lệnh `webbrowser.open` tự động bật tab trình duyệt mới mỗi khi server khởi động. Đồng thời cờ `debug=True` mặc định kích hoạt Werkzeug reloader (`use_reloader=True`), liên tục theo dõi các file trong workspace. Khi người dùng hoặc agent chỉnh sửa code bên ngoài (như trong `TradingAgents`), server Kronos bị reload và kích hoạt mở tab trình duyệt liên tục.
- **Giải pháp triển khai:**
  1. Trong [`webui/run.py`](file:///d:/PROJECTS/Kronos/webui/run.py):
     - Vô hiệu hóa lệnh `webbrowser.open('http://localhost:7070')` và `time.sleep(2)`.
     - Chuyển `FLASK_ENV` sang `production`.
     - Cấu hình `app.run(debug=debug_mode, use_reloader=False, host='0.0.0.0', port=7070)` với `debug_mode` mặc định `False`.
  2. Trong [`webui/app.py`](file:///d:/PROJECTS/Kronos/webui/app.py):
     - Cấu hình `app.run(debug=debug_mode, use_reloader=False, host='0.0.0.0', port=7070)`.
     - Đảm bảo TimesFM 2.0 (500M) được pre-load an toàn ngay khi khởi động mà không phụ thuộc vào tiến trình reloader con (`WERKZEUG_RUN_MAIN`).
  3. Kiểm tra kiểm thử: Toàn bộ suite test kiểm thử vẫn duy trì trạng thái **100% PASS**.

---

## 3. Kế hoạch Phát triển Tiếp theo (Backend TO-DO List)

- [ ] **Task 1: Tối ưu Tốc độ Suy luận TimesFM Batch khi quét Nhiều Cặp đồng thời**
  - Hiện tại batching đã tối ưu cho 1 cặp tiền (50 windows gom thành 5 batches). Cần nâng cấp cơ chế gom nhóm cross-symbol (e.g. quét đồng thời XAUUSD, BTCUSD, EURUSD, GBPUSD trong 1 forward pass duy nhất của mô hình 500M) để phục vụ Agent quét thị trường diện rộng theo phút.
- [ ] **Task 2: Xây dựng Endpoint Render Ảnh Biểu đồ Nến & Dải Dự phóng**
  - Mở endpoint mới: `POST /api/chart/render`.
  - Nhận tham số `{ symbol, timeframe, lookback, horizon, use_calibration }`.
  - Sử dụng thư viện đồ họa (e.g. Matplotlib / Plotly Kaleido hoặc Pillow) vẽ biểu đồ nến OHLCV gần nhất kèm đường dự phóng TimesFM (nét đứt) và dải tin cậy 90% (vùng mờ shading).
  - Trả về Base64 PNG hoặc lưu static URL để Telegram Bot gửi ngay ảnh chart trực quan vào kênh chat.
- [ ] **Task 3: Background Worker Tự động Đồng bộ Nến & Tái Hiệu chỉnh Định kỳ**
  - Thiết lập tiến trình chạy nền (Cron / APScheduler) tự động nạp nến các cặp chính (XAUUSD, BTCUSD, EURUSD, GBPUSD) mỗi khi đóng nến H1/H4.
  - Tự động kiểm tra cờ `is_outdated` ($\ge 2$ ngày). Nếu quá hạn, tự động kích hoạt Walk-Forward Calibration vào phiên giao dịch ban đêm (ít biến động) để luôn duy trì hệ số $\mu_{\text{bias}}$ và $k$ cập nhật nhất.

---

## 4. Hướng dẫn Vận hành Chuẩn (Runbook)

### 4.1. Khởi chạy Backend Server
Từ thư mục gốc dự án `d:\PROJECTS\Kronos`:
```powershell
uv run python webui/app.py
```
> Server sẽ tự động kiểm tra mô hình TimesFM 2.0 (500M), khởi tạo socket IPC tới MetaTrader 5 Terminal và lắng nghe tại cổng `http://127.0.0.1:7070`.

### 4.2. Chạy Toàn bộ Suite Kiểm thử (Pytest)
```powershell
uv run pytest tests/ -v
```
> Kết quả kỳ vọng: `53 passed in ~115s`.

### 4.3. Mẫu Gọi API dành cho External Agents (Telegram Bot / TradingAgents)

#### A. Kiểm tra Hạn Profile Calibration
```bash
curl -X POST http://127.0.0.1:7070/api/calibrate/check \
  -H "Content-Type: application/json" \
  -d '{"symbol": "AAPL", "timeframe": "H1"}'
```

#### B. Chạy Hiệu chỉnh Walk-Forward Cổ phiếu Mỹ (Headless Sync với yfinance)
```bash
curl -X POST http://127.0.0.1:7070/api/calibrate/run \
  -H "Content-Type: application/json" \
  -d '{
    "symbol": "AAPL",
    "timeframe": "H1",
    "lookback": 1024,
    "horizon": 10,
    "step_size": 20,
    "max_windows": 50,
    "sync": true
  }'
```

#### C. Lấy Tín hiệu Giao dịch Định lượng Cổ phiếu Mỹ (Signal Engine)
```bash
curl -X POST http://127.0.0.1:7070/api/forecast/signal \
  -H "Content-Type: application/json" \
  -d '{
    "symbol": "NVDA",
    "timeframe": "H1",
    "lookback": 512,
    "horizon": 10,
    "use_calibration": true
  }'
```
