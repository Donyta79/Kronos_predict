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



