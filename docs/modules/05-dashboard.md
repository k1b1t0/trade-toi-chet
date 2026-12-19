# Tài Liệu Kỹ Thuật Phân Hệ 05: Web Dashboard Streamlit, Tự Động Hóa Pipeline & Báo Cáo (`src/dashboard/` + `main.py` + `scripts/`)

> **Package**: `src/dashboard/` · **Pipeline CLI**: `main.py` · **Mock Bootstrap**: `scripts/`  
> **Kiểm thử Tự động**: `tests/test_dashboard.py`, `tests/test_dashboard_components.py`, `tests/test_dashboard_contracts.py`, `tests/test_dashboard_backtest_contracts.py` (11 test)  
> **Ánh xạ Học phần IT4930 (`02-ds`)**:
> - **Bài 1 (Lecture 1 — Tổng quan Khoa học Dữ liệu)**: Phát biểu bài toán hỗ trợ ra quyết định đầu tư định lượng trên rổ VN30 và trình bày trọn vẹn quy trình khép kín `Thu thập → Tích hợp & Làm sạch → Khám phá & Đồ thị → Học máy & SOTA → Mô phỏng & Triển khai` qua 5 Tabs.
> - **Bài 5–6 (Lecture 5–6 — Trực quan hóa Đa biến Tương tác)**: Dashboard trực quan hóa đa chiều bằng `Streamlit + Plotly`: biểu đồ nến Candlestick, Scatter PCA, Đồ thị mạng lưới Network Graph, Equity Curve & Drawdown, kèm bộ thanh trượt (Slider) điều chỉnh tham số mô phỏng thời gian thực.
> - **E2E Automation**: Tự động hóa toàn bộ đường ống bằng 1 lệnh duy nhất `uv run python main.py --mode mock|offline|live`.

---

## 1. Tổng Quan & Mục Tiêu Thiết Kế

Phân hệ 05 là **tầng cuối cùng** của đường ống, chịu trách nhiệm tích hợp toàn bộ kết quả của 4 phân hệ trước thành một sản phẩm demo trực quan cho hội đồng chấm (tiêu chí *"Cần hoàn thiện giao diện mới được 9.5"*):

1. **Web App Streamlit 5 Tabs** (`src/dashboard/app.py`): Sidebar chọn mã VN30 + 4 tham số mô phỏng (ngưỡng xác suất, vốn, stop-loss, take-profit); 5 Tabs khớp trình tự bài giảng `02-ds` — Thu thập & Tin tức → EDA & Đồ thị → Học máy & SOTA → Mô phỏng T+2.5 → Khuyến nghị tín hiệu.
2. **Pipeline Tự động** (`main.py`): 3 chế độ chạy an toàn — `mock` (sinh dữ liệu mẫu + kiểm thử hợp đồng ~1 giây; tự từ chối ghi đè `data/processed/` đã có kết quả thật, trừ khi thêm `--force`), `offline` (demo bảo vệ không cần mạng, ~36 giây) và `live` (kéo dữ liệu mới nhất rồi chạy toàn bộ).
3. **Mock Data Bootstrap** (`scripts/`): Sinh 9 file dữ liệu mẫu đúng 100% Schema Contract cho cả nhóm code song song từ Ngày 1 theo cơ chế Schema-First (khi Phân hệ 02 chưa merge, dashboard vẫn trình diễn đầy đủ).

**Nguyên tắc tích hợp then chốt**: Dashboard **tái sử dụng trực tiếp logic thật** của các phân hệ chứ không viết lại — chọn model quán quân bằng `select_optimal_model_and_threshold()` (Phân hệ 04), slider Tab 4 gọi thẳng `simulate_strategy()` (Phân hệ 04), mock tái sử dụng `BENCHMARK_COLS`, `FEATURE_COLS`, `METADATA_COLS` (Phân hệ 03) và các hàm metric tài chính `compute_cagr_pct`, `compute_sharpe_and_sortino` (Phân hệ 04).

---

## 2. Kiến Trúc & Luồng Dữ Liệu

```text
┌───────────────────────────────────────────────────────────────────────────┐
│                     KIẾN TRÚC PHÂN HỆ 05 (TẦNG 5)                          │
└───────────────────────────────────────────────────────────────────────────┘
                                                                             │
  data/raw/*.parquet (A)      data/processed/* (B, C, D hoặc mock)          │
          │                            │                                    │
          ▼                            ▼                                    │
  ┌──────────────────────────────────────────────┐                          │
  │  src/dashboard/loaders.py (12 loader @cache) │                          │
  │  - tra ve None an toan + log warning          │                          │
  │  khi file chua duoc sinh                      │                          │
  └──────────────────┬───────────────────────────┘                          │
                     ▼                                                       │
  ┌─────────────────────────────────────────────────────────────────────┐   │
  │                    src/dashboard/app.py (5 Tabs)                     │   │
  │                                                                     │   │
  │  [Tab 1] Nen + SMA + Volume + Bang tin cam xuc   (doc prices/news)  │   │
  │  [Tab 2] PCA Scatter + Network Graph + PageRank  (doc clusters/pr)  │   │
  │  [Tab 3] SOTA Benchmark + Feature Importance     (doc bench/fi)     │   │
  │  [Tab 4] Slider -> simulate_strategy() (D)       (doc tuning/pred)  │   │
  │  [Tab 5] Top-3 khuyen nghi split='live'          (doc predictions)  │   │
  └─────────────────────────────────────────────────────────────────────┘   │
                                                                             │
  ┌─────────────────────────────────────────────────────────────────────┐   │
  │  main.py --mode {mock|offline|live}                                  │   │
  │  mock:    scripts/generate_mock_data -> kiem tra 9/9 hop dong (~1s) │   │
  │  offline: (B chua merge -> fallback mock) -> C train -> D backtest  │   │
  │  live:    A keo data moi -> chay tiep chuoi offline                 │   │
  └─────────────────────────────────────────────────────────────────────┘   │
```

**Cơ chế chống nghẽn cổ chai**: Khi `src.processing` (Phân hệ 02) chưa có entrypoint `build_feature_dataset` / `run_eda_and_graph_analysis`, `main.py --mode offline` tự phát hiện qua `importlib` + `getattr` và fallback về `features_all.parquet` sẵn có (mock), in thông báo rõ ràng — khi B merge code thì chuỗi thật tự kích hoạt mà không cần sửa dòng nào của E.

---

## 3. Cấu Trúc Mã Nguồn & Đặc Tả Từng File

### 3.1. Package `src/dashboard/` (12 file, mỗi file ≤ 130 dòng)

| Tên File | Số dòng | Chức năng & Các hàm chính |
|---|---|---|
| [`__init__.py`](../../src/dashboard/__init__.py) | 4 | Giao diện public của package, docstring hướng dẫn khởi chạy. |
| [`app.py`](../../src/dashboard/app.py) | 113 | Điểm khởi chạy Web App: `main()` nap dữ liệu, `_render_sidebar()` (chọn mã VN30 + 4 tham số mô phỏng, trả `SimParams`), điều phối 5 Tabs. Tự bootstrap `sys.path` để lệnh `uv run streamlit run src/dashboard/app.py` chạy đúng trong mọi môi trường. |
| [`loaders.py`](../../src/dashboard/loaders.py) | 100 | 12 loader có `@st.cache_data` (`load_prices`, `load_features`, `load_predictions`, `load_equity_curve`,...): đọc `.parquet`/`.csv`, chuẩn hóa `date`, trả `None` an toàn kèm log khi file chưa tồn tại. |
| [`ui_common.py`](../../src/dashboard/ui_common.py) | 124 | Tiện ích chung: `format_vnd()`, `format_pct()` (định dạng tiếng Việt), `select_champion()` (gọi lại `select_optimal_model_and_threshold` của Phân hệ 04), `build_equity_figure()` (6 đường NAV + 2 vùng Drawdown), `style_backtest_summary()`, `TypedDict SimParams`. |
| [`tab1_market_news.py`](../../src/dashboard/tab1_market_news.py) | 120 | Tab 1 (Bài L2): `compute_sma_lines()`, `build_candlestick_figure()` (nến + SMA20/50 + volume 2 hàng), `build_news_styler()` (gradient đỏ→vàng→xanh theo `sentiment_score`), `render()`. |
| [`tab2_eda_graph.py`](../../src/dashboard/tab2_eda_graph.py) | 76 | Tab 2 (Bài L3, L4, L10-11): `build_pca_scatter_figure()` (4 cụm K-Means), `build_pagerank_bar_figure()` (Top 10 dẫn dắt), `render()`. |
| [`network_graph.py`](../../src/dashboard/network_graph.py) | 83 | Đồ thị mạng lưới tương quan VN30 (Bài L10-11): `build_network_figure()` — cạnh theo `connected_peers`, node lớn theo PageRank, màu theo Degree Centrality, `spring_layout` cố định seed. |
| [`tab3_modeling_sota.py`](../../src/dashboard/tab3_modeling_sota.py) | 91 | Tab 3 (Bài L7, L12): `split_benchmark()` (tách nhánh Regression/Classification), `build_importance_figure()` (Top 15 đặc trưng theo trung bình RF+LGBM), `render()` với hộp `st.info` trích dẫn PLOS ONE 2025 & Nature 2024. |
| [`tab4_backtest_sim.py`](../../src/dashboard/tab4_backtest_sim.py) | 89 | Tab 4 (Bài L12 & SMA M4-5): `render()` — 8 thẻ metric, bảng 6 chiến lược, Equity Curve; gọi `run_interactive_simulation()` khi slider thay đổi. |
| [`simulation.py`](../../src/dashboard/simulation.py) | 97 | `build_threshold_figure()` (Precision / Số lệnh ngày / CAGR theo ngưỡng 0.50→0.70), `run_interactive_simulation()` (bọc `simulate_strategy()` của Phân hệ 04 với tham số sidebar), `build_run_nav_figure()` (NAV mô phỏng vs Buy & Hold VN-Index). |
| [`tab5_signals.py`](../../src/dashboard/tab5_signals.py) | 116 | Tab 5: `select_latest_live_signals()` (lọc `split='live'` ngày mới nhất), `join_sentiment()`, `rank_top_signals()` (Top 3 + giá cắt lỗ −7% / chốt lời +15%), `render()` thẻ khuyến nghị + bảng xếp hạng gradient. |
| [`pipeline.py`](../../src/dashboard/pipeline.py) | 102 | Logic 3 chế độ: `run_mock_mode()`, `run_offline_mode()`, `run_live_mode()`, `_load_processing_entrypoints()` (importlib mềm dẻo), `_step()` đo thời gian từng bước. |
| [`cli.py`](../../src/dashboard/cli.py) | 42 | CLI khởi chạy Streamlit (`uv run python -m src.dashboard.cli [--port] [--headless]`). |

### 3.2. Mock Bootstrap `scripts/` (11 file)

| Tên File | Số dòng | Chức năng |
|---|---|---|
| `generate_mock_data.py` | 80 | CLI điều phối: `build_all()` sinh 9 file theo thứ tự Tầng 2→3→4, in dung lượng từng file. |
| `mock_indicators.py` | 111 | `build_indicators()` tính 25+ chỉ báo thật (SMA/EMA/MACD/RSI/Stoch/BB/ATR/OBV) vector hóa theo ticker từ **giá thật** `data/raw/prices.parquet`; khai báo `FEATURES_SCHEMA_COLS` (56 cột chuẩn hợp đồng). |
| `mock_features.py` | 83 | `build_mock_features()`: ghép news + macro, gán nhãn `target_*` (NaN đúng 10 phiên cuối `live`), gán `split` theo mốc `TRAIN_END_DATE`/`VAL_END_DATE`. |
| `mock_graph_outputs.py` | 116 | PCA 2D + K-Means 4 cụm (`clusters_pca.csv`) và đồ thị tương quan Pearson ≥ 0.6 → PageRank (`graph_pagerank.csv`), chỉ tính trên `split ∈ {train, validation}` (chống look-ahead). |
| `mock_model_outputs.py` | 96 | `predictions.parquet` (xác suất sigmoid hóa từ tín hiệu thật + noise có seed), `feature_importance.csv` (Dirichlet). |
| `mock_benchmark_rows.py` | 46 | 8 dòng `sota_benchmark.csv` — đúng 100% tên mô hình, `paper_reference`, `BENCHMARK_COLS` (kể cả cột `pearson_corr` có trong code thật của Phân hệ 03). |
| `mock_equity_outputs.py` | 81 | `equity_curve.parquet`: NAV của VN-Index/SBV/Equal-Weight lấy từ **giá thật**, 3 chiến lược model là random walk có drift cố định seed. |
| `mock_summary_outputs.py` | 81 | `backtest_summary.csv`: tính lại 6 chiến lược bằng đúng hàm metric của Phân hệ 04. |
| `mock_backtest_outputs.py` | 80 | `threshold_tuning.csv` (quy luật: ngưỡng ↑ → precision ↑, số lệnh ↓) + điều phối 3 file Tầng 4. |
| `validate_mock_outputs.py` | 59 | `validate_mock_outputs()`: kiểm 9 file khớp 100% tên cột + số dòng tối thiểu. |

### 3.3. `main.py` (49 dòng) & Bộ kiểm thử (3 file, 11 test)

- `main.py`: `argparse --mode {mock,offline,live}` (mặc định `offline`), điều hướng `_RUNNERS`, in tổng kết thời gian + exit code.
- `tests/test_dashboard_contracts.py` (3 test) + `tests/test_dashboard_backtest_contracts.py` (1 test): hợp đồng 9 file mock khớp `API_CONTRACTS.md` (schema, dtype, split, nhãn NaN ở live, quy luật tuning).
- `tests/test_dashboard_components.py` (4 test): đơn vị cho thành phần Tab 1–3 + helper định dạng.
- `tests/test_dashboard.py` (3 test): đơn vị cho Tab 4–5 (gọi thật `simulate_strategy`), champion fallback, và **smoke test toàn App** bằng `streamlit.testing.v1.AppTest` (tự skip nếu chưa sinh `data/processed`).

---

## 4. Thuật Toán & Công Thức Sử Dụng

1. **Chọn model quán quân động** (Tab 4/5): tái sử dụng `select_optimal_model_and_threshold()` của Phân hệ 04 — sắp xếp `threshold_tuning.csv` theo `sharpe_ratio → cagr_pct → precision` giảm dần, lọc `total_trades >= 10`; fallback `("proba_lgbm", 0.55)` khi chưa có dữ liệu.
2. **Mô phỏng tương tác Tab 4**: mỗi lần slider thay đổi, gọi `simulate_strategy()` với `top_k=3`, `max_slots=10`, khớp mua `open_{t+1}`, khóa bán T+3, phí 0.15% + thuế 0.10% — đúng engine backtest của Phân hệ 04.
3. **Giá khuyến nghị Tab 5**: `stop_loss_price = close × (1 − 0.07)`, `take_profit_price = close × (1 + 0.15)` (theo `DEFAULT_STOP_LOSS` / `DEFAULT_TAKE_PROFIT` của Phân hệ 04).
4. **Định dạng tiền tệ**: `format_vnd()` thay dấu phẩy bằng chấm (`1.000.000 ₫`) theo quy tắc tiếng Việt.
5. **Mock có chủ đích seed cố định** (`RANDOM_SEED = 42`): mọi file sinh lại đều giống hệt nhau (tái lập được), số liệu chỉ mang tính trình diễn và **bị ghi đè bởi pipeline thật** khi chạy `--mode offline`.

---

## 5. Thống Kê Kết Quả & Hiệu Năng Thực Đo

| Chỉ số | Giá trị thực đo |
|---|---|
| Số file Python của phân hệ | 24 file (12 `src/dashboard/` + 11 `scripts/` + `main.py`), tất cả ≤ 130 dòng |
| Sinh mock (`--mode mock`) | **0.95 giây** — 9 file PASS hợp đồng 9/9 |
| Pipeline offline (`--mode offline`) | **36.6 giây** (MODELING 26.7s + BACKTESTING 9.8s), exit 0 |
| Bộ test | **34/34 PASS toàn repo** (23 cũ + 11 mới của E) |
| Dữ liệu mock | `features_all`: 58.450 dòng × 56 cột · `predictions`: 21.540 dòng × 18 cột · `clusters_pca`/`graph_pagerank`: 30 mã · `equity_curve`: 458 phiên test |
| Cổng chất lượng | `ruff check` 0 lỗi · `ty check` 0 lỗi · smoke test AppTest 0 exception |

---

## 6. Hướng Dẫn Chạy & Kiểm Thử Module Dashboard

```bash
# 1. Sinh dữ liệu mẫu chuẩn hợp đồng (~1 giây, cần cho lần chạy dashboard đầu tiên)
uv run python main.py --mode mock

# 2. Chạy pipeline thật đầu-cuối (offline, an toàn demo bảo vệ, không cần mạng)
uv run python main.py --mode offline

# 3. Mở Web Dashboard 5 Tabs
uv run streamlit run src/dashboard/app.py

# 4. Hoặc khởi chạy qua CLI của phân hệ (hỗ trợ --port, --headless)
uv run python -m src.dashboard.cli --headless --port 8502

# 5. Chạy bộ kiểm thử tự động (unit + data contract + smoke test app)
uv run pytest tests/test_dashboard.py tests/test_dashboard_components.py tests/test_dashboard_contracts.py tests/test_dashboard_backtest_contracts.py -v
```

> **Lưu ý dữ liệu**: `data/processed/` là artifact tái lập được (được `.gitignore`), sau khi clone repo hãy chạy bước 1 trước khi mở dashboard. Khi Phân hệ 02–04 bàn giao dữ liệu thật, dashboard tự động đọc dữ liệu thật mà không cần thay đổi code.
