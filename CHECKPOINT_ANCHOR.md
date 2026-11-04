# ⚓ MỐC KIỂM SOÁT KIẾN TRÚC & KẾ HOẠCH PHÁT TRIỂN (CHECKPOINT ANCHOR)

Tài liệu neo giữ trạng thái hệ thống, lịch sử giải quyết lỗi cốt lõi, danh sách công việc tiếp theo (TO-DO List), và quy chuẩn hướng dẫn vận hành chuẩn cho **Kronos Time-Series Backend**.

---

## 1. Trạng thái Hệ thống Hiện tại (Current System State)

| Tiêu chí | Trạng thái | Chi tiết Đánh giá |
| :--- | :---: | :--- |
| **Mô hình Dự báo** | :white_check_mark: HOÀN THIỆN | Google TimesFM 2.0 (500M Parameters), Context Length = 1024 nến |
| **Data Engine MT5** | :white_check_mark: HOÀN THIỆN | Unified Fetch Pipeline (`fetch_mt5_candles_unified`), Thread-safe Lock |
| **Độ ổn định API** | :white_check_mark: HOÀN THIỆN | Đã fix triệt để lỗi 500, bọc try...except và log traceback toàn diện |
| **Khung thời gian (TF)** | :white_check_mark: HOÀN THIỆN | Hỗ trợ 21 timeframe (M1..MN1), nhận diện chữ hoa, chữ thường (`m15`), số (`"15"`) |
| **Đa Tài sản (Multi-Asset)** | :white_check_mark: HOÀN THIỆN | Tự động phân giải hậu tố broker (`XAUUSDm`, `BTCUSD.raw`, `GBPUSD+`...) |
| **Tốc độ Walk-Forward** | :white_check_mark: TỐI ƯU HÓA | Batched Inference (Batch 10), rút ngắn 50 windows từ >2 phút xuống ~35s |
| **Bộ Kiểm thử (Pytest)** | :white_check_mark: 100% PASS | **12/12 test cases** (Unit, Integration, Headless API, Adaptive Windows) |
| **Dịch vụ Backend** | :white_check_mark: HOẠT ĐỘNG | Lắng nghe tại `http://0.0.0.0:7070` |
| **Chuẩn hóa Git & .gitignore** | :white_check_mark: HOÀN THIỆN | Loại trừ nến .csv, profiles .json, checkpoints lớn, .venv; duy trì .gitkeep |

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
uv run pytest tests/test_calibration.py tests/test_headless_flow.py -v
```
> Kết quả kỳ vọng: `12 passed in ~6.5s`.

### 4.3. Mẫu Gọi API dành cho External Agents (Telegram Bot / TradingAgents)

#### A. Kiểm tra Hạn Profile Calibration
```bash
curl -X POST http://127.0.0.1:7070/api/calibrate/check \
  -H "Content-Type: application/json" \
  -d '{"symbol": "XAUUSD", "timeframe": "H1"}'
```

#### B. Chạy Hiệu chỉnh Walk-Forward Tự động (Headless Sync)
```bash
curl -X POST http://127.0.0.1:7070/api/calibrate/run \
  -H "Content-Type: application/json" \
  -d '{
    "symbol": "BTCUSD",
    "timeframe": "H4",
    "lookback": 1024,
    "horizon": 15,
    "step_size": 20,
    "max_windows": 50
  }'
```

#### C. Lấy Tín hiệu Giao dịch Định lượng (Signal Engine)
```bash
curl -X POST http://127.0.0.1:7070/api/forecast/signal \
  -H "Content-Type: application/json" \
  -d '{
    "symbol": "XAUUSD",
    "timeframe": "H1",
    "lookback": 512,
    "horizon": 10,
    "use_calibration": true
  }'
```
