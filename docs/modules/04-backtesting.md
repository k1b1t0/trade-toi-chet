# Tài Liệu Kỹ Thuật Phân Hệ 04: Backtesting Định Lượng & Mô Phỏng T+3 (`src/backtesting/`)

> **Package**: `src/backtesting/`  
> **Notebook Minh họa**: [04_backtest_sim.ipynb](../../notebooks/04_backtest_sim.ipynb)  
> **Kiểm thử Tự động**: `tests/test_backtesting.py`, `tests/test_backtesting_pipeline.py` + dữ liệu giả lập dùng chung `tests/backtest_fixtures.py` (6 test cases)  
> **Ánh xạ Học phần IT4930 (`02-ds`) & SMA Zoomcamp**:
> - **Bài 12 (Lecture 12 — Đánh giá thực nghiệm trên miền ứng dụng thực tế)**: Chuyển hóa xác suất dự báo học máy thành hiệu quả tài chính ròng sau phí & thuế trên dữ liệu out-of-sample.
> - **SMA Zoomcamp (Module 4 & Module 5)**: Quét ngưỡng xác suất (Threshold Tuning), chi phí giao dịch thực tế, chọn lọc Top-K, quản trị rủi ro Stop-loss / Take-profit và tái đầu tư lãi kép (Compounding).

---

## 1. Tổng Quan & Kiến Trúc Luồng Dữ Liệu

Phân hệ `src/backtesting/` là tầng thứ 4 của đường ống `TradeToiChet`, đọc xác suất dự báo từ `data/processed/predictions.parquet` cùng giá OHLC (`data/raw/prices.parquet`) và lãi suất điều hành SBV (`data/raw/macro.parquet`), thực hiện tinh chỉnh ngưỡng trên tập `validation` (đã purge) và mô phỏng so sánh **6 chiến lược** trên tập `test` (`>= 2025-01-01`).

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                  LUỒNG HOẠT ĐỘNG CỦA SRC/BACKTESTING/                      │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │ 1. Load & Align Inputs            │
                    │  • predictions.parquet            │
                    │  • prices.parquet (OHLC thực tế)  │
                    │  • macro.parquet (sbv_policy_rate)│
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │ 2. Threshold Tuning (Val 2024)    │
                    │  • Purge 10 phiên cuối 2024 / mã  │
                    │  • Quét tau in [0.50 .. 0.70]     │
                    │  • Khóa cứng (best_model, tau*)   │
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │ 3. Out-of-Sample Test (2025+)     │
                    │  • 3 Benchmarks: SBV, VNI, EW-VN30│
                    │  • 3 ML Strategies: RF, MLP,      │
                    │    Best-Model Top-3 + T+3 SL/TP   │
                    │  • Khớp mua open_{t+1}, phí 0.40% │
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │ 4. Export Chuẩn Hợp Đồng          │
                    │  ├── threshold_tuning.csv         │
                    │  ├── backtest_summary.csv         │
                    │  └── equity_curve.parquet         │
                    └───────────────────────────────────┘
```

---

## 2. Cấu Trúc Mã Nguồn (`src/backtesting/`)

Toàn bộ mã nguồn gồm **9 file** tuân thủ quy tắc Single Responsibility (`< 130` dòng/file):

| File | Số dòng | Vai trò & Các hàm/lớp chính |
|---|---|---|
| `__init__.py` | 52 | Export public API (`simulate_strategy`, `run_backtest_simulations`, ...) |
| `constants.py` | 76 | Hằng số vốn (`100M VND`), phí/thuế, lưới ngưỡng `0.50..0.70`, schema cột chuẩn |
| `metrics.py` | 126 | `compute_drawdown_series`, `compute_cagr_pct`, `build_daily_rf_series`, `compute_sharpe_and_sortino`, `summarize_nav_performance` |
| `order_rules.py` | 71 | `OpenPosition`, `build_price_lookup`, `evaluate_exit_price` (khóa T+3, gap-down SL, ưu tiên SL > TP) |
| `engine.py` | 115 | `simulate_strategy` (dùng chung cho CLI backtest và slider Tab 4 Streamlit) |
| `benchmarks.py` | 107 | `simulate_sbv_savings`, `simulate_vnindex_buy_hold`, `simulate_equal_weight_vn30` |
| `tuning.py` | 110 | `purge_validation_tail`, `run_threshold_tuning`, `select_optimal_model_and_threshold` |
| `pipeline.py` | 127 | `run_backtest_simulations` (chạy trọn gói 6 chiến lược và xuất 3 file hợp đồng) |
| `cli.py` | 58 | Giao diện dòng lệnh `uv run python -m src.backtesting.cli` |

---

## 3. Công Thức Tài Chính & Quy Tắc Giao Dịch HOSE

1. **Chi phí giao dịch ròng 2 chiều (Round-trip Cost tại Việt Nam)**:
   $$\text{Total Fee Rate} = 0.15\%\text{ (phí mua)} + 0.15\%\text{ (phí bán)} + 0.10\%\text{ (thuế bán)} = 0.40\%$$
2. **Tỷ suất sinh lời kép hàng năm (CAGR)**:
   $$\text{CAGR} = \left(\frac{V_{\text{final}}}{V_{\text{initial}}}\right)^{\frac{252}{N_{\text{trading\_days}}}} - 1$$
3. **Sharpe & Sortino Ratio** (lãi suất phi rủi ro động theo ngày từ `sbv_policy_rate`):
   $$r_{f,d} = (1 + r_{\text{SBV,annual}})^{1/252} - 1, \quad \text{Sharpe} = \frac{\overline{r_d - r_{f,d}}}{\sigma(r_d)}\sqrt{252}, \quad \text{Sortino} = \frac{\overline{r_d - r_{f,d}}}{\sigma_{\text{down}}(r_d)}\sqrt{252}$$
4. **Maximum Drawdown (MDD)**:
   $$\text{Drawdown}_t = \frac{\text{NAV}_t - \max_{s \le t}\text{NAV}_s}{\max_{s \le t}\text{NAV}_s}, \quad \text{MDD} = \min_t(\text{Drawdown}_t)$$
5. **Quy tắc khớp lệnh & quản trị rủi ro T+3 (xấp xỉ bảo thủ T+2.5)**:
   - Tín hiệu phát sinh cuối ngày $t$ chỉ khớp mua tại giá mở cửa `open_{t+1}` (triệt tiêu Look-ahead Bias), giới hạn tối đa `10 slot` mở cùng lúc và tái đầu tư lãi kép theo `NAV`.
   - Khóa bán trong 2 phiên đầu sau khi mua (`sessions_held < 3`).
   - Từ phiên thứ 3 đến phiên thứ 10: nếu mở cửa gap-down qua mức cắt lỗ (`-7%`) thì khớp đúng giá `open`; nếu trong cùng 1 phiên chạm cả Stop-loss (`-7%`) và Take-profit (`+15%`) thì **ưu tiên tính Stop-loss trước**. Hết phiên 10 chưa chạm SL/TP $\to$ đóng lệnh theo giá `close`.

---

## 4. Đầu Ra Chuẩn Hợp Đồng & Lệnh Kiểm Tra

3 file xuất ra tại `data/processed/` theo [API_CONTRACTS.md](../architecture/API_CONTRACTS.md):
- `threshold_tuning.csv`: Kết quả quét ngưỡng `0.50..0.70` (bước `0.02`) trên `validation` (đã purge 10 phiên cuối 2024).
- `backtest_summary.csv`: Bảng tổng hợp 6 chiến lược trên `test` (`>= 2025-01-01`).
- `equity_curve.parquet`: Chuỗi `NAV` và `Drawdown %` hàng ngày của 6 chiến lược phục vụ biểu đồ Tab 4 Streamlit.

### Câu lệnh kiểm tra:
```bash
# Chạy kiểm thử tự động (Unit + Contract Tests)
uv run pytest tests/test_backtesting.py tests/test_backtesting_pipeline.py -v

# Kiểm tra lint & type safety
uvx ruff check src/ tests/
uvx ty check --python .venv src/ tests/

# Chạy pipeline backtesting độc lập (sau khi có data/processed/predictions.parquet)
uv run python -m src.backtesting.cli
```

---

## 5. Thống Kê Kết Quả Thực Đo Trên Dữ Liệu VN30 Thật

### 5.1. Threshold tuning trên Validation 2024 (đã purge 10 phiên cuối)
- Mô hình và ngưỡng được chọn: **`proba_rf`, $\tau^* = 0.50$**, với 49 lệnh, Precision 0.490, CAGR 6.81%, Sharpe 0.358 và MDD −4.63%.
- Với `proba_lgbm`, ngưỡng tốt nhất cũng là 0.50 (39 lệnh, Sharpe 0.195).
- $\tau^*$ nằm ở **biên dưới** của lưới `[0.50, 0.70]`. Số lệnh mỗi ngưỡng chỉ từ 0 đến 49, nên khác biệt Sharpe giữa các ngưỡng có độ tin cậy thống kê thấp.

### 5.2. Mô phỏng 6 chiến lược trên Test (`>= 2025-01-01`, vốn 100 triệu VNĐ)

| Chiến lược | CAGR (%) | Sharpe | Max DD (%) | Số lệnh | Win rate (%) | Phí + thuế (VNĐ) |
|---|---|---|---|---|---|---|
| Equal-Weight VN30 | **28.45** | **1.058** | −17.48 | 30 | 73.3 | 0 |
| Buy & Hold VN-Index | 18.38 | 0.714 | −18.11 | 1 | 100.0 | 0 |
| **Best-Model Top-3 + T+3 SL/TP** | 9.51 | 0.362 | −16.07 | 268 | 48.9 | 11,914,036 |
| Random Forest (Val-Tuned Threshold) | 4.76 | 0.109 | −22.92 | 228 | 51.8 | 10,014,491 |
| Savings Benchmark (SBV) | 4.49 | 0.000 | 0.00 | 0 | 0.0 | 0 |
| MLP Neural Net | −1.53 | −0.305 | −25.84 | 127 | 52.0 | 4,949,065 |

### 5.3. Diễn giải
- Chiến lược đề xuất có lãi và vượt gửi tiết kiệm, nhưng **thua cả hai benchmark mua và giữ**: kém VN-Index 8.9 điểm % CAGR và kém Equal-Weight 18.9 điểm %. Max drawdown chỉ nông hơn VN-Index khoảng 2 điểm %.
- Stop-loss / take-profit và Top-3 cải thiện rõ so với quy tắc ngưỡng thuần: CAGR cao hơn `rf_rule` 4.7 điểm %, MDD nông hơn 6.9 điểm %.
- Phí và thuế chiếm khoảng 11.9% vốn ban đầu. Engine không tính phí cho các benchmark mua và giữ, nên so sánh nghiêng nhẹ có lợi cho benchmark nhưng không đổi kết luận.
- Hướng cải thiện: mở rộng lưới ngưỡng xuống dưới 0.50, dùng walk-forward nhiều năm validation, thêm bộ lọc chế độ thị trường, giảm tần suất lệnh, và bootstrap kiểm định chênh lệch Sharpe.
