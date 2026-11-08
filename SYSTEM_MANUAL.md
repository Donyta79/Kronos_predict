# 📖 SỔ TAY KỸ THUẬT & THUẬT TOÁN ĐỊNH LƯỢNG (SYSTEM MANUAL)

Tài liệu hướng dẫn kỹ thuật toàn diện cho hệ thống **Kronos AI Time-Series Engine**, bao gồm thông số triển khai môi trường, kiến trúc mạng nơ-ron nền tảng **Google TimesFM 2.0 (500M)**, và các công thức toán học định lượng dùng trong chuẩn hóa nến, hiệu chỉnh sai số Walk-Forward và tạo tín hiệu giao dịch tự động.

---

## 1. Thông số Môi trường Vận hành

| Hạng mục | Giá trị Cấu hình | Ghi chú Chi tiết |
| :--- | :--- | :--- |
| **Hệ điều hành** | Windows Server / Windows 10/11 x64 | Đã tích hợp MetaTrader 5 Terminal Native Client |
| **Runtime Python** | Python 3.11.9 (quản lý bởi `uv`) | Môi trường ảo tại `.venv/` |
| **Mô hình AI** | `google/timesfm-2.0-500m-pytorch` | Tự động tải từ Hugging Face Hub (torch_model.ckpt) |
| **Phần cứng Thực thi** | CPU (Đa luồng AVX2/AVX-512) / CUDA | Mặc định `backend="cpu"` tương thích cao, hỗ trợ GPU CUDA |
| **Cổng Dịch vụ (Port)** | `7070` (`http://127.0.0.1:7070`) | Endpoint lắng nghe toàn cục `0.0.0.0:7070` |
| **Cầu nối Sàn MT5** | `MetaTrader5` Python Package | Kết nối IPC Socket trực tiếp vào MT5 Terminal (IC Markets Global) |
| **Quản lý Luồng** | `threading.Lock` & `threading.RLock` | An toàn đa luồng cho kết nối MT5 và tiến trình Walk-Forward |

---

## 2. Kiến trúc Mô hình Nền tảng Google TimesFM 2.0 (500M)

TimesFM (Time Series Foundation Model) phiên bản 2.0 được huấn luyện trước trên hơn 100 tỷ điểm dữ liệu chuỗi thời gian thực nghiệm:

- **Số lượng Tham số:** 500 Triệu (500M Parameters).
- **Độ sâu Mạng (`num_layers`):** 50 Transformer Layers.
- **Kích thước Embedding (`model_dims`):** 1280 Hidden Dimensions.
- **Chiều dài Ngữ cảnh (`context_len`):** **1024 nến lịch sử** (cho phép bao quát chu kỳ thị trường rộng gấp đôi bản 1.0).
- **Độ dài Dự phóng Tối đa (`horizon_len`):** 128 nến tương lai.
- **Kích thước Patch Đầu vào / Đầu ra:** `input_patch_len = 32`, `output_patch_len = 128`.

### Chuẩn hóa Tỷ lệ Tương đối (Relative Scaling)
Để mô hình nắm bắt được xung lực động lượng xu hướng mà không bị sai lệch thang giá tuyệt đối giữa các thời kỳ, mảng giá đóng cửa được co giãn tương đối theo mức giá gần nhất:
$$\tilde{x}_t = \frac{x_t}{P_0}, \quad \forall t \in [0, L-1]$$
Trong đó $P_0 = x_{L-1}$ là giá đóng cửa mới nhất của chuỗi lịch sử. Sau khi TimesFM suy luận điểm dự phóng $\tilde{y}$, giá trị thực tế được tái lập:
$$\hat{y}_t = \tilde{y}_t \times P_0, \quad \forall t \in [0, H-1]$$

---

## 3. Thuật toán Hiệu chỉnh Tự động Walk-Forward (Auto-Calibration Engine)

### 3.1. Cơ chế Cửa sổ Trượt (Rolling-Window)
Bộ dữ liệu gồm $N$ nến OHLCV được chia thành các cửa sổ trượt tịnh tiến theo thời gian với bước trượt $S$ (step size, e.g. 20 nến):
- **Cửa sổ Lịch sử (In-sample Context):** $[i - L : i]$ độ dài $L$ (lookback, e.g. 1024 nến).
- **Cửa sổ Thực tế (Out-of-sample Ground Truth):** $[i : i + H]$ độ dài $H$ (horizon, e.g. 10 hoặc 15 nến).

### 3.2. Đo lường Sai số Hệ thống (Systematic Bias $\mu_{\text{bias}}$)
Sai số phần trăm tương đối tại từng điểm dự báo so với mốc giá gốc $P_{\text{base}} = x_{i-1}$:
$$e_t^{\text{rel}} = \frac{\hat{y}_t - y_t}{P_{\text{base}}}$$
Sai số hệ thống $\mu_{\text{bias}}$ (tỷ lệ thiên lệch trung bình):
$$\mu_{\text{bias}} = \frac{1}{K} \sum_{k=1}^K e_k^{\text{rel}}, \quad \text{Systematic Bias Pct} = \mu_{\text{bias}} \times 100\%$$
- $\mu_{\text{bias}} > +0.05\%$: Mô hình có xu hướng **đoán già** (Over-estimating).
- $\mu_{\text{bias}} < -0.05\%$: Mô hình có xu hướng **đoán non** (Under-estimating).

### 3.3. Hệ số Co giãn Độ dốc Động (Dynamic Slope Gain $k$)
Đo lường mức độ phản ứng của mô hình so với bước nhảy thực tế tại nến cuối chu kỳ dự phóng:
$$\Delta_{\text{actual}} = y_{i+H-1} - P_{\text{base}}, \quad \Delta_{\text{pred}} = \hat{y}_{i+H-1} - P_{\text{base}}$$
Hệ số $k$ được giải bằng phương pháp hồi quy bình phương tối thiểu (OLS) không chặn:
$$k = \frac{\sum \Delta_{\text{actual}} \times \Delta_{\text{pred}}}{\sum (\Delta_{\text{pred}})^2}$$
Nhằm đảm bảo an toàn và tránh phóng đại nhiễu cực đoan, hệ số $k$ được kẹp (clip) trong dải an toàn:
$$k_{\text{clamped}} = \text{clip}(k, 0.1, 3.5)$$

### 3.4. Công thức Hiệu chỉnh Dự báo Live (Live Calibration Formula)
Khi tạo dự báo tương lai thực tế tại thời điểm hiện tại với giá cơ sở $P_{\text{current}}$, giá trị dự báo hiệu chỉnh $\hat{y}_t^{\text{calibrated}}$ được tính:
$$\hat{y}_t^{\text{calibrated}} = P_{\text{current}} + k_{\text{clamped}} \times (\hat{y}_t^{\text{raw}} - P_{\text{current}}) - (\mu_{\text{bias}} \times P_{\text{current}})$$

### 3.5. Dải Tin cậy Thực nghiệm (Empirical Quantile Bounds 90%)
Dựa trên phân phối sai số tương đối lịch sử $e^{\text{rel}}$, xác định phân vị thứ 5 ($p_{05}$) và phân vị thứ 95 ($p_{95}$):
$$\text{Upper Bound}_t = \hat{y}_t^{\text{calibrated}} - (p_{05} \times P_{\text{current}})$$
$$\text{Lower Bound}_t = \hat{y}_t^{\text{calibrated}} - (p_{95} \times P_{\text{current}})$$

---

## 4. Thuật toán Tạo Tín hiệu Định lượng (Quantitative Signal Engine)

Được kích hoạt tự động tại endpoint `POST /api/forecast/signal`:

### 4.1. Độ dốc Tuyến tính Tương lai (Future Slope $S$)
Tính độ dốc hồi quy tuyến tính (% thay đổi mỗi thanh nến) trên quỹ đạo dự báo $H$ bước:
$$r_t = \frac{\hat{y}_t^{\text{calibrated}} - P_{\text{current}}}{P_{\text{current}}} \times 100\%, \quad \forall t \in \{1, 2, \dots, H\}$$
$$S = \frac{\sum_{t=1}^H (t - \bar{t})(r_t - \bar{r})}{\sum_{t=1}^H (t - \bar{t})^2}$$

### 4.2. Độ Bất định Mô hình ($\sigma_{\text{uncertainty}}$)
Độ bất định kết hợp giữa phương sai phần dư của đường dốc dự báo và độ biến động thực tế gần nhất của thị trường:
$$\sigma_{\text{residual}} = \sqrt{\frac{1}{H} \sum_{t=1}^H \left(r_t - (\bar{r} + S \times (t - \bar{t}))\right)^2}$$
$$\sigma_{\text{hist}} = \text{std}\left(\frac{x_t - x_{t-1}}{x_{t-1}} \times 100\%\right)$$
$$\sigma_{\text{uncertainty}} = \max\left(\sigma_{\text{residual}}, \frac{\sigma_{\text{hist}}}{\sqrt{H}}, 0.02\%\right)$$

### 4.3. Tỷ số Tín hiệu trên Nhiễu (Signal-to-Noise Ratio - SNR)
$$\text{SNR} = \frac{|S|}{\sigma_{\text{uncertainty}}}$$

### 4.4. Quy tắc Quyết định Lệnh (Action Decision Matrix)

| Điều kiện Phán đoán | Hành động (`action`) | Độ tin cậy (`confidence`) |
| :--- | :--- | :--- |
| $\text{SNR} \ge 2.0$ & $S \ge +0.10\%$ | `STRONG_BUY` | `HIGH` |
| $\text{SNR} \ge 1.2$ & $S \ge +0.05\%$ | `BUY` | `MEDIUM` |
| $\text{SNR} \ge 2.0$ & $S \le -0.10\%$ | `STRONG_SELL` | `HIGH` |
| $\text{SNR} \ge 1.2$ & $S \le -0.05\%$ | `SELL` | `MEDIUM` |
| Các trường hợp còn lại ($\text{SNR} < 1.2$ hoặc $\|S\| < 0.05\%$) | `HOLD` | `LOW` |

### 4.5. Thiết lập Mức giá Thực thi Động (Dynamic SL/TP)
- **Mục tiêu Chốt lời ($\Delta_{\text{TP}}$):**
  $$\Delta_{\text{TP}} = \max\left(|\hat{y}_H^{\text{calibrated}} - P_{\text{current}}|, 0.05\% \times P_{\text{current}}, 1.5 \times \sigma_{\text{uncertainty}} \times P_{\text{current}}\right)$$
- **Mức Cắt lỗ ($\Delta_{\text{SL}}$) theo Tỷ lệ Risk/Reward Ratio $\text{RRR} = 1.4$:**
  $$\Delta_{\text{SL}} = \frac{\Delta_{\text{TP}}}{1.4}$$
- Khi lệnh là `BUY`:
  $$\text{TP} = P_{\text{current}} + \Delta_{\text{TP}}, \quad \text{SL} = P_{\text{current}} - \Delta_{\text{SL}}$$
- Khi lệnh là `SELL`:
  $$\text{TP} = P_{\text{current}} - \Delta_{\text{TP}}, \quad \text{SL} = P_{\text{current}} + \Delta_{\text{SL}}$$

---

## 5. Bảng Ánh xạ Timeframe MT5 & Cơ chế Co giãn Cửa sổ (Adaptive Windows)

### 5.1. Bảng Ánh xạ Chuẩn hóa Timeframe

Hàm `normalize_timeframe(tf_input)` hỗ trợ tự động giải mã mọi định dạng đầu vào:

| Ký hiệu Chuẩn | Mã Số Enum MT5 | Hằng số Thư viện MT5 | Chuỗi Đầu vào Chấp nhận |
| :---: | :---: | :--- | :--- |
| **M1** | `1` | `mt5.TIMEFRAME_M1` | `"M1"`, `"m1"`, `"1"` |
| **M2** | `2` | `mt5.TIMEFRAME_M2` | `"M2"`, `"m2"`, `"2"` |
| **M3** | `3` | `mt5.TIMEFRAME_M3` | `"M3"`, `"m3"`, `"3"` |
| **M5** | `5` | `mt5.TIMEFRAME_M5` | `"M5"`, `"m5"`, `"5"` |
| **M10** | `10` | `mt5.TIMEFRAME_M10` | `"M10"`, `"m10"`, `"10"` |
| **M15** | `15` | `mt5.TIMEFRAME_M15` | `"M15"`, `"m15"`, `"15"` |
| **M30** | `30` | `mt5.TIMEFRAME_M30` | `"M30"`, `"m30"`, `"30"` |
| **H1** | `16385` | `mt5.TIMEFRAME_H1` | `"H1"`, `"h1"`, `"60"` |
| **H2** | `16386` | `mt5.TIMEFRAME_H2` | `"H2"`, `"h2"`, `"120"` |
| **H4** | `16388` | `mt5.TIMEFRAME_H4` | `"H4"`, `"h4"`, `"240"` |
| **H6** | `16390` | `mt5.TIMEFRAME_H6` | `"H6"`, `"h6"`, `"360"` |
| **H8** | `16392` | `mt5.TIMEFRAME_H8` | `"H8"`, `"h8"`, `"480"` |
| **H12** | `16396` | `mt5.TIMEFRAME_H12` | `"H12"`, `"h12"`, `"720"` |
| **D1** | `16408` | `mt5.TIMEFRAME_D1` | `"D1"`, `"d1"`, `"1440"` |
| **W1** | `32769` | `mt5.TIMEFRAME_W1` | `"W1"`, `"w1"`, `"10080"` |
| **MN1** | `49153` | `mt5.TIMEFRAME_MN1` | `"MN1"`, `"mn1"`, `"43200"` |

### 5.2. Thuật toán Co giãn Cửa sổ Tự động (Adaptive Window Sizing)
Khi gửi yêu cầu hiệu chỉnh với $W_{\text{requested}}$ (ví dụ 50 cửa sổ), số nến lý thuyết cần có là:
$$N_{\text{needed}} = L + (W_{\text{requested}} \times S) + H$$
Với $L = 1024, H = 15, S = 20, W = 50 \implies N_{\text{needed}} = 2039$ nến.

Khi broker hoặc tài sản chỉ cung cấp $N_{\text{available}}$ nến thực tế:
1. **Kiểm tra Ngưỡng tối thiểu:**
   Nếu $N_{\text{available}} < L + H$, trả về lỗi **HTTP 400 Bad Request** với thông báo không đủ mức tối thiểu.
2. **Co giãn Linh hoạt (Adaptive Resizing):**
   Nếu $N_{\text{available}} < N_{\text{needed}}$, hệ thống tự động tính số cửa sổ khả thi tối đa:
   $$W_{\text{actual}} = \max\left(1, \left\lfloor\frac{N_{\text{available}} - L - H}{S}\right\rfloor\right)$$
   Tiến trình hiệu chỉnh tiếp tục chạy trơn tru với $W_{\text{actual}}$ cửa sổ mà không phát sinh lỗi tràn mảng hoặc làm gián đoạn API của Agent.

---

## 6. Quy chuẩn Quản lý Dữ liệu Nến Tạm & Checkpoint TimesFM Ngoài Git

Nhằm duy trì kho lưu trữ Git nhẹ, sạch và tuân thủ chuẩn DevOps Machine Learning:

### 6.1. Quản lý Trọng số Mô hình TimesFM (Model Weights & Checkpoints)
- Checkpoint của TimesFM 2.0 500M (`torch_model.ckpt`) có kích thước ~2GB.
- **Cơ chế Nạp Tự động:** Hàm `ensure_timesfm_loaded()` sử dụng thư viện `huggingface_hub.hf_hub_download` tải trực tiếp từ repository chính thức `google/timesfm-2.0-500m-pytorch`.
- **Vị trí Lưu trữ Cục bộ:** File checkpoint được lưu trong thư mục bộ nhớ đệm toàn cục của người dùng (`~/.cache/huggingface/hub/` hoặc `%USERPROFILE%\.cache\huggingface\hub\`), hoàn toàn nằm ngoài cây thư mục git của dự án.
- **Chính sách Git:** `.gitignore` chặn toàn bộ định dạng nhị phân nặng: `*.ckpt`, `*.pt`, `*.bin`, `*.safetensors`, `*.onnx`, `checkpoints/`. Khi deploy môi trường mới, server sẽ tự động fetch checkpoint một lần duy nhất trong lần khởi động đầu tiên.

### 6.2. Quy chuẩn Lưu trữ Bộ nhớ Đệm Nến MT5 & yfinance (`data/*.csv`)
- Mỗi khi `fetch_candles()` hoặc `fetch_mt5_candles_unified()` thực hiện kéo nến thành công từ MT5 Terminal hoặc Yahoo Finance, hệ thống tự động lưu bản sao tại:
  `data/{RESOLVED_SYMBOL}_{CANONICAL_TF}_{COUNT}.csv`
- **Mục đích:** Đóng vai trò là tầng Fallback Cache cục bộ. Trong trường hợp MT5 Terminal bảo trì hoặc ngắt kết nối mạng tạm thời, các endpoint dự báo và hiệu chỉnh có thể ngay lập tức đọc nến từ file cache này để duy trì hoạt động không gián đoạn.
- **Chính sách Git:** Mọi tệp dữ liệu nến `data/*.csv`, `data/*.parquet`, `data/*.feather` đều được loại trừ trong `.gitignore`. Thư mục `data/profiles/` và `data/calibration/` chỉ duy trì tệp rỗng `.gitkeep` để Git theo dõi cấu trúc cây thư mục.

---

## 7. Động cơ Lấy Dữ liệu Thị trường Kép (Dual-Source Data Engine: MT5 + Yahoo Finance Fallback)

### 7.1. Bối cảnh & Nguyên nhân Lỗi 400 Cổ phiếu Mỹ (CFD)
- Nhiều Broker MetaTrader 5 không mở sẵn toàn bộ danh mục Cổ phiếu Mỹ hoặc sử dụng định dạng tiền tố/hậu tố đặc thù (`#AAPL`, `AAPL.us`, `NVDA_i`, `MSFTm`). Khi TradingAgents hoặc Telegram Bot gọi API với mã cổ phiếu tiêu chuẩn (`AAPL`, `NVDA`), MT5 trả về rỗng khiến backend Kronos ném mã lỗi 400 Bad Request do thiếu nến.
- Ngoài ra, lịch sử nến CFD cổ phiếu trên một số tài khoản demo MT5 chỉ có vài chục nến, không đủ ngưỡng tối thiểu $L + H = 1024 + 10 = 1034$ nến để chạy Walk-Forward Auto-Calibration.

### 7.2. Quy trình Nạp Nến 4 Bước Đa Tầng (Multi-Tier Fallback Pipeline)
Hàm `fetch_candles(symbol, timeframe, n_bars=512)` tại [`webui/data_engine.py`](file:///d:/PROJECTS/Kronos/webui/data_engine.py) thực hiện tuần tự:

1. **Bước 1 - Heuristic Symbol Inspection:**
   - Phát hiện các dạng định dạng broker CFD (`#AAPL`, `AAPL.us`, `NVDA_i`).
   - Sử dụng hàm `clean_ticker_for_yfinance(symbol)` tách lọc tiền tố `#`, hậu tố `.us`, `.raw`, `_i`, `m` và chuyển dấu chấm thành gạch ngang (e.g. `BRK.B` $\rightarrow$ `BRK-B`).
2. **Bước 2 - Quét Broker MT5 với Candidate Matrix:**
   - Tạo tập hợp ký hiệu khả dĩ: `[symbol, f"#{symbol}", f"{symbol}.us", f"{symbol}m", f"{symbol}_i"]`.
   - Nếu tìm thấy trên MT5 và nạp đủ $\ge 100$ nến $\rightarrow$ trả về kết quả từ nguồn `mt5`. (Áp dụng tự động cho các cặp Forex, Vàng, Tiền ảo vốn có độ trễ cực thấp trên broker).
3. **Bước 3 - Fallback Sang Dữ liệu Thật (Yahoo Finance):**
   - Nếu MT5 không có mã hoặc nến trả về $< 100$ nến $\rightarrow$ kích hoạt tải nến thật từ Yahoo Finance (`yfinance.Ticker`).
   - Ánh xạ khung thời gian:
     - `M1 -> '1m'`, `M5 -> '5m'`, `M15 -> '15m'`, `M30 -> '30m'`
     - `H1 -> '1h'`, `H4 -> '4h'`, `D1 -> '1d'`, `W1 -> '1wk'`, `MN1 -> '1mo'`
   - Tự động chọn tham số `period`: với `1h` lấy `period='730d'` (cung cấp hơn 5000 nến); với `1d` lấy `period='5y'` (cung cấp hơn 1250 nến).
   - **Khử múi giờ (Timezone Normalization):** Áp dụng `df.index.tz_localize(None)` loại bỏ offset múi giờ (e.g. `-05:00`), chuyển toàn bộ cột `time` và `timestamps` về kiểu `datetime64[ns]` tz-naive đồng nhất với MT5.
   - Chuẩn hóa cột đầy đủ: `['time', 'open', 'high', 'low', 'close', 'tick_volume', 'volume', 'timestamps']`.
4. **Bước 4 - Fallback Cache Ngoại tuyến (Offline Local CSV):**
   - Nếu cả 2 kênh trực tuyến đều không phản hồi, tìm kiếm file CSV lớn nhất trong thư mục `data/` có tên bắt đầu bằng ký hiệu tài sản.

### 7.3. Quy Chuẩn Trả Về Mã Lỗi HTTP cho External Agents
Nhằm đảm bảo TradingAgents và Telegram Bot xử lý lỗi chính xác theo ngữ nghĩa RESTful:
- **HTTP 422 Unprocessable Entity:** Trả về khi không thể tìm thấy hoặc nạp nến cho symbol ở bất kỳ nguồn nào:
  ```json
  {
    "status": "error",
    "message": "Không thể lấy dữ liệu nến cho NONEXISTENT_TICKER"
  }
  ```
- **HTTP 400 Bad Request:** Trả về khi đã tìm thấy dữ liệu nhưng tổng số nến ít hơn yêu cầu tối thiểu $L + H$:
  ```json
  {
    "status": "error",
    "message": "Số nến không đủ mức tối thiểu. Cần ít nhất 1034 nến (lookback 1024 + horizon 10), hiện có 50 nến."
  }
  ```
- **HTTP 200 OK:** Đối với mọi cổ phiếu Mỹ phổ biến (`AAPL`, `NVDA`, `MSFT`, `TSLA`...), `yfinance` cung cấp đầy đủ hàng nghìn nến lịch sử giúp Walk-Forward Auto-Calibration và Signal Engine thực thi thành công 100%.

---

## 8. Hệ Thống Audit Log & Diagnostic Tracing (Nhật Ký Kiểm Toán & Chẩn Đoán Ngoại Lệ)

### 8.1. Cơ Chế Lưu Trữ & Xoay Vòng An Toàn Luồng (Thread-Safe Rotating File Policy)
Hệ thống Audit Log được định tuyến ghi vào file:
```text
logs/kronos_audit.log
```
- **Lớp Handler Xoay Vòng An Toàn Luồng (`ThreadSafeRotatingFileHandler`):**
  * **Giới hạn xoay vòng nghiêm ngặt:** `maxBytes = 5MB` (5,242,880 bytes), `backupCount = 2` phiên bản (`.1` và `.2`), đảm bảo dung lượng lưu trữ trên đĩa luôn được kiểm soát chặt chẽ $\le 15\text{MB}$.
  * **Chế độ Mở Trì Hoãn (`delay = True`):** File chỉ được tạo và mở khi phát sinh sự kiện log thực sự đầu tiên, tránh chiếm giữ file descriptor rỗng khi khởi động.
  * **Đồng bộ hóa Luồng Tránh Xung Đột Windows (Anti-Locking with `threading.RLock`):** Bọc các thao tác `emit()` và `doRollover()` bằng khóa tái nhập reentrant lock. Trong quá trình xoay vòng file (`doRollover`), luồng ghi chủ động gọi `stream.flush()` và `stream.close()` trước khi đổi tên file, loại trừ triệt để lỗi xung đột file đang mở trên Windows (`[WinError 32] The process cannot access the file because it is being used by another process`).
- **Cơ chế Đệm Hàng đợi Bất đồng bộ (Asynchronous Queue Buffering):** Sử dụng `QueueHandler` đưa các log record vào hàng đợi bộ nhớ `queue.Queue(-1)` ngay lập tức (thời gian đẩy vào hàng đợi $< 0.05\text{ms}$), sau đó luồng nền `QueueListener` chịu trách nhiệm xuất ra đĩa và console, loại bỏ hoàn toàn độ trễ I/O khỏi tiến trình xử lý request.

### 8.2. Định Dạng Chuẩn Hóa & Schema Dữ Liệu
Mỗi dòng log tuân thủ cú pháp tiền tố định danh kết hợp với chuỗi JSON có cấu trúc:
```text
[YYYY-MM-DD HH:MM:SS] [LEVEL] [REQUEST_ID] [SYMBOL_TF] - {"request_id": "...", ...}
```
- **Console Terminal:** Hiển thị màu ANSI (Cyan cho Request ID UUID, Magenta cho Cặp tiền, Green/Yellow/Red cho mức độ nghiêm trọng).
- **Cấu trúc JSON Payload chi tiết:**
  | Trường | Kiểu dữ liệu | Ý nghĩa & Giá trị mẫu |
  | :--- | :--- | :--- |
  | `request_id` | `string` | UUID định danh duy nhất cho từng phiên gọi (e.g. `c195849a-6458-4e8e-a600-2234304b2322`) |
  | `timestamp` | `string` | Thời điểm ghi nhận dạng `YYYY-MM-DD HH:MM:SS` |
  | `endpoint` | `string` | Đường dẫn API tiếp nhận (e.g. `/api/calibrate/run`, `/api/forecast/signal`) |
  | `symbol` | `string` | Mã tài sản chuẩn hóa (e.g. `XAUUSD`, `BTCUSD`, `AAPL`) |
  | `timeframe` | `string` | Khung thời gian giao dịch (e.g. `H1`, `D1`, `M15`) |
  | `input_params` | `dict` | Tham số gọi API (`lookback`, `horizon`, `step_size`, `max_windows`) |
  | `data_source` | `string` | Nguồn dữ liệu thực tế: `'mt5'`, `'yfinance'`, `'cache'`, hoặc `'none'` |
  | `actual_bars_fetched`| `int` | Số lượng nến thực tế kéo được từ data engine |
  | `start_time` / `end_time` | `string` | Mốc thời gian mở nến đầu tiên và đóng nến cuối cùng trong chuỗi |
  | `data_validation_status`| `string` | Trạng thái nến: `'Đủ'` ($\ge$ yêu cầu), `'Thiếu'` ($<$ yêu cầu), `'Rỗng'` ($=0$) |
  | `sliding_steps` | `dict` | Thống kê số cửa sổ tính được, thời gian chạy TimesFM trung bình mỗi bước trượt |
  | `latency_ms` | `float` | Tổng thời gian xử lý toàn bộ request tính bằng mili-giây |
  | `status` | `string` | Trạng thái kết thúc: `'success'` hoặc `'error'` |
  | `status_code` | `int` | Mã trạng thái HTTP phản hồi (200, 400, 409, 422, 500) |
  | `error_code` | `string` | Mã phân loại lỗi chuẩn hóa (xem bảng chẩn đoán bên dưới) |
  | `reason` | `string` | Nguyên nhân gây lỗi chi tiết |
  | `suggestion` | `string` | Hướng dẫn khắc phục cụ thể cho Client / TradingAgents |
  | `exception_details` | `dict` | Loại ngoại lệ, thông điệp lỗi, giá trị biến cục bộ (`local_vars`) và Stack Trace |

### 8.3. Ma Trận Chẩn Đoán Lỗi & Phản Hồi Tức Thì
Khi xảy ra sự cố, Kronos tự động chẩn đoán và trả về JSON phản hồi kèm mã lỗi và gợi ý xử lý:

| Mã Lỗi (`error_code`) | Mã HTTP | Nguyên nhân Thường gặp | Gợi ý Khắc phục (`suggestion`) |
| :--- | :---: | :--- | :--- |
| `DATA_NOT_FOUND` | `422` | Ký hiệu mã không có trên MT5 và Yahoo Finance | Kiểm tra lại ký hiệu mã giao dịch trên MT5 (tiền tố #, hậu tố .us/.raw/m) hoặc kết nối mạng. |
| `INSUFFICIENT_DATA` | `400` | Số nến kéo được ít hơn mức tối thiểu $L + H$ | Tăng số lượng nến nạp hoặc giảm lookback/horizon để phù hợp với số nến hiện có. |
| `CALIBRATION_BUSY` | `409` | Tiến trình Walk-Forward khác đang chiếm dụng tài nguyên | Đợi tiến trình hiện tại hoàn tất trước khi kích hoạt lần chạy mới. |
| `ZERO_DIVISION` | `500` | Mẫu số bằng 0 trong công thức tính phần trăm hoặc hồi quy OLS | Kiểm tra dữ liệu nến đầu vào có chứa giá trị 0 hoặc mức giá đứng yên hoàn toàn khiến mẫu số bằng 0. |
| `SLICING_OUT_OF_BOUNDS`| `500` | Chỉ số cửa sổ trượt vượt ngoài giới hạn mảng nến | Giảm số lượng max_windows, giảm lookback hoặc tăng số nến lịch sử kéo về từ MT5/yfinance. |
| `NAN_VALUE_DETECTED` | `500` | Chuỗi nến có ô trống hoặc TimesFM sinh NaN/Inf | Làm sạch dữ liệu nến bằng dropna() hoặc ffill() trước khi nạp vào mô hình TimesFM. |
| `PYDANTIC_VALIDATION_ERROR`| `400` | Sai định dạng kiểu dữ liệu đầu vào | Kiểm tra kiểu dữ liệu của symbol (str), timeframe (str), lookback (int), horizon (int) trong request body. |
| `MODEL_NOT_AVAILABLE` | `500` | Thư viện TimesFM chưa được cài hoặc chưa nạp checkpoint | Cài đặt thư viện timesfm và tải checkpoint PyTorch phù hợp. |

### 8.4. Hướng Dẫn Tra Cứu Lỗi Dành Cho Quản Trị Viên & AI Agents
1. **Kiểm tra theo Request ID:**
   Khi nhận phản hồi lỗi từ API (có header `X-Request-ID` hoặc trường `request_id` trong JSON), có thể lọc ngay vết log:
   ```powershell
   Select-String -Path logs/kronos_audit.log -Pattern "<REQUEST_ID>"
   ```
2. **Xem 10 sự kiện gần nhất bằng Python Script:**
   ```powershell
   uv run python -c "from kronos.services.audit_logger import read_recent_audit_logs; [print(l) for l in read_recent_audit_logs(max_lines=10)]"
   ```

---

## 9. Chiến Lược Thích Ứng Dữ Liệu 3 Cấp Độ (3-Tier Adaptive Calibration) & Cơ Chế Chống Lỗi Toán Học

### 9.1. Thách thức Đặc thù của Khung Tuần (W1)
Trên khung nến Tuần (`W1` hoặc `1WK`), mỗi năm chỉ sinh ra trung bình khoảng 52 thanh nến:
- Một tài sản giao dịch 3 năm chỉ tích lũy được $\sim 156$ nến.
- Một chu kỳ 5 năm tích lũy được $\sim 260$ nến.
- Nếu áp đặt tham số mặc định của khung giờ/ngày ($L=1024, H=10, S=20, W=50$), hệ thống đòi hỏi tới:
  $$\text{Needed Bars} = L + (W \times S) + H = 1024 + (50 \times 20) + 10 = 2034 \text{ nến} \quad (\sim 39 \text{ năm lịch sử!})$$
Điều này dẫn tới việc 100% các yêu cầu hiệu chỉnh khung W1 đều bị trả về lỗi `400 Bad Request` hoặc `422 Unprocessable Entity` nếu không có cơ chế thích ứng chuyên biệt.

### 9.2. Ba Kịch Bản Thích Ứng Dữ Liệu Cốt Lõi

Trước khi bước vào quy trình trượt Walk-Forward, `calibrate_service.py` thẩm định tổng số nến thực tế kéo được ($N = \text{len}(df)$):

```mermaid
flowchart TD
    Start["Nạp Nến Khung Thời Gian (N bars)"] --> CheckTF{"Có phải Khung Tuần W1?"}
    
    CheckTF -- "Không (H1, H4, D1...)" --> CheckNorm{"N >= L + H?"}
    CheckNorm -- "Không" --> Err400["HTTP 400: INSUFFICIENT_DATA"]
    CheckNorm -- "Có" --> AdaptWin["Tự động co giãn Windows:\nW_actual = max(1, (N - L - H) // S)"]
    AdaptWin --> ExecNorm["Chạy Walk-Forward Calibrator"]
    
    CheckTF -- "Đúng (W1)" --> CheckN{"Phân loại theo N"}
    CheckN -- "KỊCH BẢN 1: N >= Needed" --> Scen1["KỊCH BẢN 1 (ĐỦ DỮ LIỆU)\n- ADAPTIVE_MODE = 'DEFAULT'\n- Chạy nguyên vẹn L, W, S, H\n- Status: success"]
    CheckN -- "KỊCH BẢN 2: 150 <= N < Needed" --> Scen2["KỊCH BẢN 2 (THIẾU NHẸ)\n- ADAPTIVE_MODE = 'ADAPTED_SUCCESS'\n- W_adj = max(5, min(W, 15))\n- S_adj = max(5, (N*0.3)//W_adj)\n- L_adj = N - W_adj*S_adj - H - 5\n- Log audit [ADAPTIVE-CALIB]"]
    CheckN -- "KỊCH BẢN 3: N < 150" --> Scen3["KỊCH BẢN 3 (DỮ LIỆU QUÁ ÍT)\n- HTTP 200 OK (Không ném 4xx/5xx)\n- Status: 'INSUFFICIENT_DATA'\n- Min required: 150 bars\n- Recommendation: Chuyển sang D1"]
```

#### Chi tiết 3 Kịch bản:
1. **KỊCH BẢN 1 (ĐỦ DỮ LIỆU - $N \ge L + W \times S + H$):**
   - Giữ nguyên toàn bộ tham số mặc định của request.
   - Trạng thái phản hồi: `"adaptive_mode": "DEFAULT"`, `"status": "success"`.
2. **KỊCH BẢN 2 (THIẾU DỮ LIỆU NHẸ - $150 \le N < \text{Needed}$ trên W1):**
   - Tự động co giãn tham số để tận dụng tối đa dữ liệu hiện có mà vẫn giữ tính toàn vẹn thống kê:
     $$W_{\text{adjusted}} = \max(5, \min(W, 15))$$
     $$S_{\text{adjusted}} = \max\left(5, \left\lfloor\frac{N \times 0.3}{W_{\text{adjusted}}}\right\rfloor\right)$$
     $$L_{\text{adjusted}} = N - (W_{\text{adjusted}} \times S_{\text{adjusted}}) - H - 5$$
   - Ghi nhật ký audit:
     ```text
     [ADAPTIVE-CALIB] Symbol {symbol} W1 has {N} bars. Scaled down to lookback={L_adj}, windows={W_adj}, step={S_adj}
     ```
   - Trả về kết quả hoàn chỉnh với cờ `"status": "ADAPTED_SUCCESS"`, `"note": "Tự động tối ưu tham số theo lượng nến khả dụng ({N} nến)"`, `"success": True`.
3. **KỊCH BẢN 3 (DỮ LIỆU QUÁ ÍT - $N < 150$ nến trên W1):**
   - Với số nến $< 150$ ($\approx 3$ năm), mẫu dữ liệu không đủ độ tin cậy thống kê để tính phân vị sai số và hồi quy OLS.
   - Hệ thống **không ném mã lỗi 400 hay 422** để tránh kích hoạt cơ chế retry mù quáng của Telegram Bot / TradingAgents.
   - Trả về mã **HTTP 200 OK** với JSON hướng dẫn cụ thể:
     ```json
     {
       "status": "INSUFFICIENT_DATA",
       "actual_bars": 80,
       "min_required": 150,
       "recommendation": "Dữ liệu khung W1 chỉ có 80 nến, không đủ độ tin cậy thống kê. Vui lòng chuyển sang khung D1 để hiệu chỉnh."
     }
     ```

---

### 9.3. Cơ Chế Chống ZeroDivision & Sanitize NaN/Inf Toán Học

Khi dữ liệu nến thực tế có các đoạn phẳng (flat data - giá không đổi), hoặc khi mô hình suy luận gặp biến dị sinh ra giá trị vô định, hệ thống được trang bị lớp bảo vệ kép:

1. **Bảo vệ Mẫu số với $\epsilon = 10^{-7}$:**
   - Trong công thức tính sai số phần trăm:
     $$e_t^{\text{rel}} = \frac{\hat{y}_t - y_t}{P_{\text{base}} + \epsilon}$$
   - Trong hồi quy OLS tính Dynamic Gain $k$:
     $$\text{denom} = \sum (\Delta_{\text{pred}})^2$$
     $$\text{Nếu } \text{denom} < 10^{-7} \implies k = 1.0$$
2. **Kẹp Giới hạn Biên độ (Value Clipping):**
   - Giới hạn sai số tương đối $e_t^{\text{rel}}$ và thiên lệch $\mu_{\text{bias}}$ trong khoảng $[-10.0, 10.0]$ (tương đương $\pm 1000\%$).
   - Giới hạn hệ số $k_{\text{raw}}$ trước khi kẹp dải thực thi $[0.1, 3.5]$.
3. **Khử và Chuẩn hóa Toàn bộ Giá trị NaN/Inf:**
   - Sử dụng `np.nan_to_num(arr, nan=0.0, posinf=..., neginf=...)` trên toàn bộ mảng `delta_actuals`, `delta_preds`, `calibrated_arr`, `clean_upper`, `clean_lower` trước khi chuyển đổi sang danh sách Python và đóng gói JSON.

---

### 9.4. Quản Trị Giới Hạn Thời Gian Thực Thi (30s Timeout Protection)

Đối với các chuỗi nến dài hoặc khi CPU chịu tải cao, một phiên Walk-Forward có thể kéo dài vượt quá ngưỡng chờ của Reverse Proxy hoặc Bot Telegram:
- Tham số `timeout_seconds = 30.0` được theo dõi liên tục trước mỗi batch suy luận TimesFM.
- Nếu phát hiện `(time.time() - start_time) > timeout_seconds` và đã hoàn thành ít nhất 1 cửa sổ trượt:
  - Vòng lặp Walk-Forward tự động ngắt sớm (`break`).
  - Hệ thống tổng hợp các chỉ số $\mu_{\text{bias}}$, $k$, $p_{05}$, $p_{95}$ trên tập hợp các cửa sổ đã tính xong.
  - Gắn cờ cảnh báo trong profile metadata và response JSON:
    ```json
    {
      "partial_calibration": true,
      "completed_windows": 12,
      "target_windows": 50,
      "message": "Hiệu chỉnh hoàn tất một phần do đạt ngưỡng thời gian tối đa 30s"
    }
    ```

---

## 10. Quản Trị Bộ Nhớ PyTorch & Cách Ly Biến Tensor Cục Bộ (Memory Management)

Nhằm đảm bảo backend hoạt động liên tục trong môi trường production không bị tràn bộ nhớ (OOM) khi xử lý khối lượng lớn request đồng thời:

### 10.1. Hàm Thu Gom Rác & Xả Cache (`release_memory`)
Được triển khai trong [`kronos/services/forecast_service.py`](file:///d:/PROJECTS/Kronos/kronos/services/forecast_service.py) và [`kronos/services/calibrate_service.py`](file:///d:/PROJECTS/Kronos/kronos/services/calibrate_service.py):
```python
def release_memory() -> None:
    """Chủ động thu dọn rác và xả bộ đệm CUDA cache"""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
```

### 10.2. Context Manager & Decorator An Toàn (`managed_inference_memory`)
Mọi chu trình tính toán dự báo hoặc hiệu chỉnh đều được bao bọc trong khối bảo đảm `try...finally:`:
- Dù thuật toán hoàn thành thành công hay bị ngắt bởi ngoại lệ / dữ liệu không hợp lệ, `release_memory()` luôn được bảo đảm gọi ở bước dọn dẹp cuối cùng.
- Trong các vòng lặp trượt nhiều batch của `WalkForwardCalibrator`, các biến `batch_histories` và `batch_preds` được giải phóng bằng `del` ngay sau khi ghi nhận thống kê cửa sổ, sau đó kích hoạt `release_memory()` định kỳ sau từng batch.

### 10.3. Nguyên Tắc Cách Ly Biến Tensor Cục Bộ
- **Tuyệt đối không lưu giữ Tensor trong Global State:** Trừ bản thân kiến trúc mô hình `tfm` được nạp sẵn trong RAM khi khởi động, toàn bộ input tensor, patch embeddings, và intermediate logits của PyTorch chỉ tồn tại trong phạm vi hàm (local stack frame) và bị hủy ngay khi hàm trả về danh sách Python floats (`.tolist()`).





