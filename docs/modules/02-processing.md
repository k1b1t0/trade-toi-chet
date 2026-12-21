# Tài Liệu Kỹ Thuật Phân Hệ 02: Tích Hợp Dữ Liệu, Kỹ Nghệ Đặc Trưng, PCA & Đồ Thị PageRank (`src/processing/`)

> **Package**: `src/processing/`  
> **Notebook Minh họa**: [02_eda_and_graph.ipynb](../../notebooks/02_eda_and_graph.ipynb)  
> **Kiểm thử Tự động**: [test_processing.py](../../tests/test_processing.py) + [test_processing_contracts.py](../../tests/test_processing_contracts.py) (5 test cases)  
> **Ánh xạ Học phần IT4930 (`02-ds`)**:
> - **Bài 3 (Lecture 3 — Tích hợp & Làm sạch dữ liệu)**: Gộp 3 nguồn (`prices`, `macro`, `news_sentiment`), nắn vector OHLC lệch nguồn, xử lý khuyết thiếu nhân quả bằng `ffill()` (tuyệt đối không `bfill()`), clip ngoại lai `return_1d` ở `±15%` và kỹ nghệ 34+ đặc trưng chuẩn hóa không đơn vị.
> - **Bài 4 (Lecture 4 — EDA, Giảm chiều PCA & Phân cụm K-Means)**: Chuẩn hóa `StandardScaler`, giảm chiều 2D `PCA` và phân cụm `KMeans(K=4)` trên dữ liệu lịch sử (`<= 2024-12-31`).
> - **Bài 5–6 (Lecture 5–6 — Trực quan hóa đa biến)**: Boxplot theo ngành, phân tích mùa vụ theo Quý (`PLOS ONE 2025`), Heatmap tương quan 30×30 và Scatter PCA.
> - **Bài 10–11 (Lecture 10–11 — Phân tích Liên kết Đồ thị)**: Xây dựng đồ thị tương quan Pearson (`corr >= 0.60`) và xếp hạng cổ phiếu dẫn dắt bằng `PageRank` + `Degree Centrality`.

---

## 1. Tổng Quan & Kiến Trúc Luồng Dữ Liệu

Phân hệ `src/processing/` là tầng thứ 2 của đường ống `TradeToiChet`, chuyển đổi 3 bảng dữ liệu thô trong `data/raw/` thành bộ đặc trưng tổng hợp `features_all.parquet` (56 cột) cùng 2 bảng phân tích cấu trúc thị trường (`clusters_pca.csv`, `graph_pagerank.csv`).

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                   LUỒNG HOẠT ĐỘNG CỦA SRC/PROCESSING/                      │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │ 1. Load, Merge & Sanitize (loader)│
                    │  • Lọc 30 mã VN30, gộp macro/news │
                    │  • Nắn 41 dòng OHLC lệch (H/L)    │
                    │  • ffill() nhân quả, 0% bfill()   │
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │ 2. Indicators (indicators.py)     │
                    │  • Lag returns, Trend, RSI, Stoch │
                    │  • True Range ATR, OBV slope      │
                    │  • Sentiment MA5, RS, Seasonality │
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │ 3. Labels & Splits (labels.py)    │
                    │  • Target 10d & Int32 class (>1.5%)│
                    │  • Cửa sổ T+3..T+10 (H_max/L_min) │
                    │  • Bỏ 60 phiên warm-up, giữ live  │
                    └────────┬─────────────────┬────────┘
                             │                 │
                             ▼                 ▼
            ┌────────────────────────┐   ┌───────────────────────────────┐
            │ features_all.parquet   │   │ Chỉ lọc <= 2024-12-31         │
            │ (56,650 x 56 cols)     │   │ (train + validation)          │
            └────────────────────────┘   └──────┬───────────────┬────────┘
                                                │               │
                                                ▼               ▼
                                 ┌───────────────────┐ ┌────────────────────┐
                                 │ clusters_pca.csv  │ │ graph_pagerank.csv │
                                 │ (30 dòng x 9 cột) │ │ (30 dòng x 5 cột)  │
                                 └───────────────────┘ └────────────────────┘
```

---

## 2. Cấu Trúc Mã Nguồn (`src/processing/`)

Toàn bộ mã nguồn gồm **8 file** tuân thủ nguyên tắc Single Responsibility (`≤ 128` dòng/file):

| File | Số dòng | Vai trò & Các hàm chính |
|---|---|---|
| [`__init__.py`](../../src/processing/__init__.py) | 39 | Export 2 entrypoint chuẩn hợp đồng: `build_feature_dataset()` và `run_eda_and_graph_analysis()` |
| [`constants.py`](../../src/processing/constants.py) | 96 | `EPS = 1e-8`, `RETURN_1D_CLIP = 0.15`, `CORR_THRESHOLD = 0.60`, `FEATURES_SCHEMA_COLS` (56 cột) |
| [`loader.py`](../../src/processing/loader.py) | 98 | `sanitize_ohlc()`, `load_and_merge_raw_data()` (left-join `macro` & `news_sentiment`, `groupby('ticker').ffill()`) |
| [`indicators.py`](../../src/processing/indicators.py) | 128 | `compute_technical_indicators()` (34+ chỉ báo vector hóa hoàn toàn theo từng `ticker`) |
| [`labels.py`](../../src/processing/labels.py) | 64 | `add_targets_and_splits()` (nhãn 10 phiên, `Int32`, cửa sổ `[t+3..t+10]`, `split`, `dropna` warm-up) |
| [`pca_clustering.py`](../../src/processing/pca_clustering.py) | 106 | `build_pca_clusters()` (`StandardScaler` + `PCA(2)` + `KMeans(4)` chỉ trên `train + validation`) |
| [`graph_pagerank.py`](../../src/processing/graph_pagerank.py) | 75 | `build_graph_pagerank()` (đồ thị tương quan `corr >= 0.60`, `PageRank` & `Degree Centrality`) |
| [`cli.py`](../../src/processing/cli.py) | 47 | Giao diện dòng lệnh `uv run python -m src.processing.cli` |

---

## 3. Quy Chuẩn Làm Sạch Dữ Liệu & Công Thức Toán Học

### 3.1. Xử lý dữ liệu bất thường từ nguồn thật (`data/raw/prices.parquet`)
Trong tổng số `58,450` bản ghi cổ phiếu VN30 (`2019-01-02 → 2026-11-20`):
- **41 dòng OHLC lệch nguồn** (`high < max(O, C)` hoặc `low > min(O, C)` — chủ yếu do làm tròn sau điều chỉnh cổ tức giai đoạn 2019–2020): `sanitize_ohlc()` nắn vector `high = max(O, H, L, C)` và `low = min(O, H, L, C)`, **tuyệt đối giữ nguyên `open` và `close`** để không sai lệch giá khớp lệnh Backtest và nhãn lợi nhuận.
- **3 dòng `volume == 0`** và **91 dòng `high == low`**: Mọi phép chia đều bảo vệ bằng `EPS = 1e-8` (và `stoch_k = 50.0` khi `high14 == low14`).
- **Mã `SSB` lên sàn muộn (`2021-03-24`, `1,414` phiên)**: Toàn bộ rolling/ewm/shift thực hiện độc lập trong `groupby("ticker", sort=False)` để không rò rỉ dữ liệu giữa các mã.
- **Chỉ clip `return_1d` ở ngưỡng `±15%`**: Bảo vệ đặc trưng trước các phiên chia tách/nhiễu đột biến nhưng giữ nguyên `close`, `return_3d..60d` và `target_return_10d`.

### 3.2. Công thức kỹ nghệ đặc trưng & chống rò rỉ tương lai
1. **True Range & Wilder ATR (`atr_14`, `natr_14`)**:
   $$\text{TR}_t = \max\left(H_t - L_t,\ |H_t - C_{t-1}|,\ |L_t - C_{t-1}|\right), \quad \text{ATR}_{14} = \text{EWM}_{\alpha=1/14}(\text{TR}_t), \quad \text{NATR}_{14} = \frac{\text{ATR}_{14}}{C_t + \epsilon}$$
2. **Wilder RSI (`rsi_14`)**: Dùng $\alpha = 1/14$ (`min_periods=14`), gán `50.0` khi cả trung bình tăng và giảm đều bằng `0`.
3. **Độ dốc dòng tiền nhân quả (`obv_slope_5d`)**:
   $$\text{OBV\_Slope}_{5,t} = \frac{\text{OBV}_t - \text{OBV}_{t-5}}{5 \cdot \text{SMA}_{20}(\text{Volume})_t + \epsilon}$$
   *(Chỉ dùng $\text{SMA}_{20}(\text{Volume})$ quá khứ, không dùng trung bình khối lượng toàn chuỗi 2019–2026).*
4. **Cửa sổ nắm giữ T+2.5 / T+3 (`max_high_next_10d`, `min_low_next_10d`)**:
   - Mua ở `open_{t+1}`, khóa bán 2 phiên đầu (`t+1, t+2`), chỉ quét đỉnh/đáy trong 8 phiên từ `t+3` đến `t+10`:
     `rolling(8).max().shift(-10)` và `rolling(8).min().shift(-10)`.
5. **Nhãn phân loại `target_class` (`Int32`)**:
   - `1` nếu `target_return_10d > 0.015`, `0` nếu `<= 0.015`, `pd.NA` cho **10 phiên cuối (`split == "live"`)**.
6. **PCA/K-Means & PageRank**: Chỉ lọc `split in ("train", "validation")` (`date <= 2024-12-31`), khóa kín tập `test`.

---

## 4. Thống Kê Kết Quả Thực Đo Trên Dữ Liệu Thật

- **`features_all.parquet`**: **`56,650` dòng × `56` cột** (`2019-04-03 → 2026-11-20`, bỏ `1,800` dòng warm-up 60 phiên đầu của 30 mã):
  - `train`: `35,110` | `validation`: `7,500` | `test`: `13,740` | `live`: `300` (`10 phiên × 30 mã`).
  - `0` giá trị `NaN` trên toàn bộ cột đặc trưng; `0` giá trị `NaN` trên nhãn của `train/validation/test`; `100% NA/NaN` trên nhãn của `live`.
- **`clusters_pca.csv`**: `30` mã chia 4 cụm: *Cụm Tăng trưởng cao* (7 mã), *Cụm Dẫn dắt thanh khoản* (11 mã), *Cụm Phòng thủ ổn định* (7 mã), *Cụm Biến động & Tích lũy* (5 mã).
- **`graph_pagerank.csv`**: Top 5 cổ phiếu dẫn dắt thị trường theo PageRank: **`MBB`** (`0.1569`), **`TCB`** (`0.1311`), **`CTG`** (`0.0880`), **`ACB`** (`0.0858`), **`STB`** (`0.0736`).
  - **Hạn chế:** ở ngưỡng `corr >= 0.60` chỉ có `26` cạnh, và `19/30` mã bị cô lập (bậc 0) với cùng một điểm PageRank `0.0108`. Vì vậy xếp hạng chỉ có ý nghĩa trong cụm Ngân hàng + `SSI`. Kết quả quét độ nhạy trong notebook 02 (mục 4b):

    | Ngưỡng | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 |
    |---|---|---|---|---|---|---|
    | Số cạnh | 189 | 121 | 76 | 50 | 26 | 12 |
    | Nút cô lập | 4 | 6 | 7 | 13 | 19 | 23 |
- **Phân phối lợi suất (train + val):** `return_1d` có độ lệch chuẩn `2.08%` và kurtosis dư `2.91`. `target_return_10d` có độ lệch chuẩn `6.88%`, skew `0.47` và kurtosis dư `5.05` (đuôi dày). `40.2%` số dòng có lợi suất 10 phiên vượt `+1.5%`.

### Câu lệnh kiểm tra:
```bash
# Chạy độc lập Phân hệ 02
uv run python -m src.processing.cli

# Chạy kiểm thử tự động (Unit + Contract Tests)
uv run pytest tests/test_processing.py tests/test_processing_contracts.py -v

# Kiểm tra lint & type safety
uv run ruff check src/ tests/ scripts/ main.py
uvx ty check --python .venv src/ tests/ scripts/ main.py
```
