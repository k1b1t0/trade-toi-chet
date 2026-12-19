# Tài Liệu Kỹ Thuật Phân Hệ 03: Học Máy & Đối Sánh SOTA (`src/modeling/`)

> **Package**: `src/modeling/`  
> **Notebook Minh họa**: `notebooks/03_modeling_sota.ipynb`  
> **Kiểm thử Tự động**: `tests/test_modeling*.py` (16 test cases, gồm 3 Data Contract Test trên dữ liệu thật tại `tests/test_modeling_contracts.py`)  
> **Ánh xạ Học phần IT4930 (`02-ds`)**:
> - **Bài 7 (Lecture 7 — Học máy cơ bản)**: Hồi quy tuyến tính (`LinearRegression`), Hồi quy Logistic (`LogisticRegression`), Cây quyết định (`DecisionTreeClassifier`), Rừng ngẫu nhiên (`RandomForestRegressor`, `RandomForestClassifier`).
> - **Bài 12 (Lecture 12 — Chiến lược đánh giá mô hình & Bộ chỉ số thực nghiệm)**: Chia tập chuỗi thời gian chống rò rỉ dữ liệu (1-Pass Temporal Split + Purge 10 phiên), bộ chỉ số Regression (`RMSE`, `MAE`, `sMAPE`, `R²`, `Pearson`) và Classification (`Accuracy`, `Precision@0.50`, `Precision@0.55`, `Recall@0.55`, `F1@0.55`, `ROC-AUC`), đối sánh trực tiếp với bài báo *PLOS ONE (2025)*.

---

## 1. Tổng Quan & Kiến Trúc Luồng Dữ Liệu

Phân hệ `src/modeling/` là tầng thứ 3 của đường ống `TradeToiChet`, đọc bảng đặc trưng tổng hợp `data/processed/features_all.parquet` (do Phân hệ 02 tạo), huấn luyện đồng thời **3 mô hình Regression** và **5 mô hình Classification & SOTA**, sau đó xuất 3 file kết quả chuẩn hợp đồng cho Phân hệ 04 (Backtesting) và Phân hệ 05 (Dashboard).

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                   LUỒNG HOẠT ĐỘNG CỦA SRC/MODELING/                        │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │ 1. Load & Validate Dataset        │
                    │    data/processed/features_all.parquet
                    │    (34 FEATURE_COLS + Targets)    │
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │ 2. 1-Pass Temporal Split & Purge  │
                    │  • train: purge 10 phiên cuối/mã  │
                    │  • val (2024) | test (2025+) | live
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │ 3. Leak-Free Preprocessing        │
                    │  • Fit SimpleImputer(median)      │
                    │  • Fit StandardScaler()           │
                    │  (CHỈ fit trên train đã purge)    │
                    └────────┬─────────────────┬────────┘
                             │                 │
             ┌───────────────┘                 └───────────────┐
             ▼                                                 ▼
┌──────────────────────────────┐               ┌──────────────────────────────┐
│ 4a. Nhánh Regression (3)     │               │ 4b. Nhánh Classification (5) │
│ • LinearRegression (GLM)     │               │ • LogisticRegression         │
│ • RandomForestRegressor      │               │ • DecisionTree (depth=10)    │
│ • LGBMRegressor (F-DEA-GBT)  │               │ • RandomForest (depth=13)    │
└────────────┬─────────────────┘               │ • LGBMClassifier             │
             │                                 │ • MLPClassifier (DANN)       │
             │                                 └──────────────┬───────────────┘
             └────────────────────────┬───────────────────────┘
                                      ▼
                    ┌───────────────────────────────────┐
                    │ 5. Export Chuẩn Hợp Đồng          │
                    │  ├── predictions.parquet          │
                    │  ├── sota_benchmark.csv           │
                    │  └── feature_importance.csv       │
                    └───────────────────────────────────┘
```

---

## 2. Cấu Trúc Mã Nguồn (`src/modeling/`)

Toàn bộ mã nguồn gồm **9 file** tuân thủ quy tắc Single Responsibility (`< 130` dòng/file):

| File | Số dòng | Vai trò & Các hàm/lớp chính |
|---|---|---|
| `__init__.py` | 72 | Export public API và entrypoint `train_and_evaluate_all_models` |
| `constants.py` | 109 | `FEATURE_COLS` (34 biến tỷ lệ `%`), `METADATA_COLS`, `FEATURE_GROUP_MAP`, `PURGE_WINDOW_SESSIONS = 10` |
| `dataset.py` | 79 | `load_feature_dataset`, `purge_train_tail`, `split_temporal_dataset` |
| `preprocessor.py` | 101 | `DataPreprocessor` (`SimpleImputer` + `StandardScaler`), `DatasetBundle`, `prepare_model_data` |
| `metrics.py` | 70 | `compute_smape`, `compute_pearson_corr`, `evaluate_regression_metrics`, `evaluate_classification_metrics` |
| `regression.py` | 129 | `RegressionResult`, `build_regression_models`, `train_and_evaluate_regression` |
| `classification.py` | 116 | `ClassificationResult`, `build_classification_models`, `train_and_evaluate_classification` |
| `exporter.py` | 122 | `build_predictions_dataframe`, `build_sota_benchmark_dataframe`, `build_feature_importance_dataframe`, `train_and_evaluate_all_models` |
| `cli.py` | 45 | Giao diện dòng lệnh `uv run python -m src.modeling.cli` |

---

## 3. Công Thức Toán Học & Quy Chuẩn Chống Rò Rỉ

1. **Purge 10 phiên cuối `train`**:
   - Với mỗi mã cổ phiếu trong `train` (`date <= 2023-12-31`), loại bỏ 10 phiên giao dịch cuối cùng ($\text{cumcount}_{\text{desc}} < 10$) vì nhãn `target_return_10d` tại các phiên này tham chiếu đến giá đóng cửa đầu năm 2024 thuộc tập `validation`.
2. **sMAPE an toàn chia cho 0**:
   $$\text{sMAPE} = \frac{100\%}{n} \sum_{i=1}^{n} \frac{2 |y_i - \hat{y}_i|}{\max(|y_i| + |\hat{y}_i|, 10^{-8})}$$
   (gán $0$ khi $|y_i| + |\hat{y}_i| \le 10^{-8}$).
3. **Ngưỡng đánh giá Classification**:
   - Nhãn mục tiêu: $y_{\text{clf}} = \mathbb{I}(\text{target\_return\_10d} > 0.015)$.
   - Tính `Accuracy` và `Precision@0.50` tại ngưỡng xác suất $p \ge 0.50$; tính `Precision@0.55`, `Recall@0.55`, `F1@0.55` tại ngưỡng $p \ge 0.55$ (phục vụ lọc tín hiệu chất lượng cao cho Backtest).
4. **Chuẩn hóa Feature Importance**:
   - Trích xuất `feature_importances_` từ `RandomForestClassifier` và `LGBMClassifier`, chuẩn hóa mỗi vector về tổng bằng $1.0$: $w_j = \frac{I_j}{\sum_k I_k}$.

---

## 4. Đầu Ra Chuẩn Hợp Đồng & Lệnh Kiểm Tra

3 file xuất ra tại `data/processed/` theo [API_CONTRACTS.md](../architecture/API_CONTRACTS.md):
- `predictions.parquet`: Các dòng `validation`, `test`, `live` kèm 10 cột metadata và 8 cột dự báo (`pred_reg_linear`, `pred_reg_rf`, `pred_reg_lgbm`, `proba_logistic`, `proba_dt`, `proba_rf`, `proba_lgbm`, `proba_mlp_sota`).
- `sota_benchmark.csv`: 8 dòng tổng hợp metric của 3 mô hình Regression và 5 mô hình Classification.
- `feature_importance.csv`: 34 dòng xếp hạng độ quan trọng từ `RandomForest` và `LightGBM` theo 6 nhóm (`LagReturn`, `Technical`, `Volume`, `Sentiment`, `Macro`, `Seasonality`).

### Câu lệnh kiểm tra:
```bash
# Chạy kiểm thử tự động (Unit + Contract Tests)
uv run pytest tests/test_modeling*.py -v

# Kiểm tra lint & type safety
uv run ruff check src/ tests/
uvx ty check --python .venv src/ tests/

# Chạy pipeline modeling độc lập (sau khi có data/processed/features_all.parquet)
uv run python -m src.modeling.cli
```

---

## 5. Thống Kê Kết Quả Thực Đo Trên Dữ Liệu VN30 Thật

Tập `train` sau purge có **34,810 dòng**, `validation` 7,500 dòng, `test` 13,740 dòng, `live` 300 dòng. Tỷ lệ mẫu dương (`target_class = 1`) là 41.1% ở train, 35.0% ở validation và 39.5% ở test. Toàn bộ số liệu được tái lập bởi `notebooks/03_modeling_sota.ipynb` (`RANDOM_SEED = 42`).

### 5.1. Nhánh Regression (`target_return_10d`): đặt cạnh nhau với Bảng 4 `PLOS ONE (2025)`

| Họ mô hình | Paper RMSE / MAE / MAPE | Nhóm RMSE / MAE (test) | Nhóm sMAPE | Nhóm R² | Nhóm Pearson |
|---|---|---|---|---|---|
| GLM / `LinearRegression` | 0.155 / 0.129 / 117.30 | 0.0783 / 0.0559 | 150.0 | −0.133 | 0.088 |
| RF / `RandomForestRegressor` | 0.155 / 0.132 / 121.42 | 0.0774 / 0.0533 | 148.4 | −0.106 | 0.064 |
| F-DEA-GBT / `LGBMRegressor` | 0.158 / **0.122** / 103.19 (Pearson 0.422) | 0.0758 / **0.0523** | 150.5 | −0.063 | 0.084 |

> Paper dự báo **lợi suất theo quý** của 26 công ty bất động sản (đặc trưng tài chính). Nhóm dự báo **lợi suất 10 phiên** của VN30, có độ lệch chuẩn trên test là 0.0736. Hai bài toán khác biến mục tiêu nên chỉ so được thứ hạng: boosting đạt MAE tốt nhất ở cả hai. `R²` âm ở cả 3 mô hình (validation: −0.24 đến −0.09) cho thấy nhánh hồi quy không đủ để giao dịch trực tiếp.

### 5.2. Nhánh Classification: chọn trên Validation 2024, báo cáo trên Test

| Mô hình | Val Precision@0.55 (số tín hiệu) | Val AUC | Test Precision@0.55 (số tín hiệu) | Test Recall@0.55 | Test AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.000 (0) | 0.516 | 0.375 (56) | 0.004 | 0.535 |
| Decision Tree (depth 10) | 0.450 (1,233) | 0.548 | 0.415 (4,175) | 0.319 | 0.522 |
| Random Forest (depth 13) | **0.667 (27)** | 0.549 | 0.475 (989) | 0.087 | 0.545 |
| LightGBM | 0.488 (43) | 0.576 | **0.628 (532)** | 0.062 | 0.553 |
| MLP (64, 32) | 0.466 (1,216) | **0.597** | 0.471 (1,309) | 0.114 | 0.516 |

- Mô hình triển khai được chọn **trên validation**: phân hệ 04 chọn `proba_rf` với $\tau^* = 0.50$ theo Sharpe của backtest validation. Precision test cao nhất của LightGBM là quan sát hậu kiểm, không dùng để chọn lại mô hình (tránh look-ahead bias).
- Accuracy ≈ 0.60 xấp xỉ mức của cách "luôn đoán 0" (0.6055 trên test), nên accuracy không phải chỉ số đánh giá chính.
- Top 5 đặc trưng (RF / LightGBM): `usd_vnd_rate`, `vnindex_volatility_20d`, `month`, `vnindex_return_10d`, `natr_14`. 4/5 là biến vĩ mô hoặc thời gian, chung cho mọi mã trong cùng một ngày, nên có rủi ro mô hình học chế độ thị trường theo thời kỳ.

### 5.3. Hạn chế
- AUC chỉ 0.52–0.60, recall ở ngưỡng 0.55 thấp, và Precision trên validation dựa trên vài chục tín hiệu.
- Thứ hạng mô hình đảo chiều giữa validation và test. Chỉ có một lần chia validation, chưa có walk-forward nhiều fold.
- Siêu tham số cố định, chưa tinh chỉnh; chưa có biến DEA / báo cáo tài chính như paper.
