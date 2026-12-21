# TradeToiChet — Hệ Thống Dự Báo Lợi Nhuận & Mô Phỏng Giao Dịch Định Lượng VN30

[![CI Pipeline](https://github.com/k1b1t0/TradeToiChet/actions/workflows/ci.yml/badge.svg)](https://github.com/k1b1t0/TradeToiChet/actions/workflows/ci.yml)

Đồ án Khoa học Dữ liệu (**IT4930**) xây dựng đường ống đầu-cuối cho thị trường chứng khoán Việt Nam (rổ **VN30 + VN-Index**, giai đoạn `2019–2026`): thu thập dữ liệu đa nguồn, phân tích cảm xúc tin tức tiếng Việt (LLM Distillation), kỹ nghệ đặc trưng, phân cụm PCA / đồ thị PageRank, học máy đối sánh SOTA và mô phỏng giao dịch định lượng.

---

## 1. Cấu Trúc Thư Mục

```text
TradeToiChet/
├── README.md                     # Hướng dẫn cài đặt & tái lập pipeline
├── AGENTS.md                     # Bản đồ hệ thống, quy chuẩn code & DoD
├── main.py                       # [05] CLI chạy tự động toàn pipeline (mock/offline/live)
├── pyproject.toml                # Quản lý phụ thuộc bằng uv
├── docs/
│   ├── architecture/             # PLAN, STRUCTURE, FLOW, API_CONTRACTS, SOTA_PAPERS
│   ├── checklists/               # CHECKLIST.md và CHECKLIST-A..E.md
│   ├── modules/                  # Tài liệu kỹ thuật từng phân hệ (01-ingestion.md, ...)
│   ├── report_outline.md         # [05] Khung báo cáo PDF 6 chương
│   ├── slide_outline.md          # [05] Khung slide bảo vệ 15 phút
│   └── papers/                   # Bài báo tham khảo (PLOS ONE 2025, Nature 2024)
├── scripts/
│   └── generate_mock_data.py     # [Dùng chung] Sinh 9 file dữ liệu mẫu đúng 100% Schema Contract
├── src/
│   ├── config.py                 # Hằng số dùng chung (VN30, mốc ngày, phí & thuế HOSE)
│   ├── ingestion/                # [01] Giá OHLCV, vĩ mô, cào CafeF & sentiment TF-IDF
│   ├── processing/               # [02] Làm sạch, 25+ chỉ báo, PCA/K-Means & PageRank
│   ├── modeling/                 # [03] Regression, Classification & SOTA Benchmark
│   ├── backtesting/              # [04] Threshold Tuning & mô phỏng giao dịch T+3 (T+2.5)
│   └── dashboard/                # [05] Web App Streamlit 5 Tabs
├── tests/                        # Bộ kiểm thử tự động (pytest)
├── notebooks/                    # Jupyter Notebooks phân tích & báo cáo
└── data/
    ├── raw/                      # prices, macro, news_sentiment, sentiment_labels (.parquet)
    ├── models/                   # sentiment_tfidf.joblib (fit <= 2023-12-31, leak-free)
    └── processed/                # Đầu ra của Phân hệ 02–04 (tái lập bằng --mode offline)
```

> **Lưu ý**: File cache cục bộ `data/tradetoichet.db` được đưa vào `.gitignore` để giữ repo nhẹ; toàn bộ dataset chuẩn đầu ra đã có sẵn trong `data/raw/` và `data/models/`.

---

## 2. Tái Lập Ingestion Pipeline Từ Repo Gốc

```bash
# 1. Clone repo và cài đặt môi trường ảo bằng uv
git clone https://github.com/k1b1t0/TradeToiChet.git
cd TradeToiChet
uv sync

# 2. (Tùy chọn) Kiểm tra ngay bộ dữ liệu sẵn có trong data/raw/
uv run pytest tests/test_ingestion.py tests/test_ingestion_contracts.py -v

# 3. Tái lập lại toàn bộ dữ liệu từ nguồn thật (Entrade OHLCV + Yahoo USD/VND + CafeF News)
# Tự động tạo cache cục bộ data/tradetoichet.db và xuất lại data/raw/*.parquet
uv run python -m src.ingestion.cli

# 4. (Tùy chọn) Chạy từng phần độc lập
uv run python -m src.ingestion.cli --skip-news          # Chỉ kéo giá OHLCV & dựng macro.parquet
uv run python -m src.ingestion.cli --skip-prices        # Chỉ cào bổ sung tin CafeF
uv run python -m src.ingestion.cli --retrain-sentiment  # Train lại model cảm xúc (<= 2023-12-31) từ sentiment_labels.parquet & chấm lại tin

# 5. Kiểm tra chất lượng code & schema hợp đồng
ruff check src/ tests/ && uvx ty check --python .venv src/ tests/ && uv run pytest -v
```

---

## 3. Chạy Pipeline Tự Động & Web Dashboard

```bash
# 1. Chạy pipeline đầu-cuối bằng 1 lệnh duy nhất (mặc định: offline — an toàn demo bảo vệ)
uv run python main.py --mode offline   # B (processing) -> C (8 models) -> D (backtest) ~45s

# 2. Sinh nhanh 9 file dữ liệu mẫu đúng 100% Schema Contract (~1 giây, cho lần chạy đầu tiên)
uv run python main.py --mode mock      # chỉ dùng khi chưa có kết quả thật
# Lưu ý: mock GHI ĐÈ data/processed/ bằng dữ liệu giả. Nếu đã có kết quả thật, lệnh sẽ dừng lại;
# muốn ghi đè thật thì thêm --force (sau đó chạy lại --mode offline trước khi demo).

# 3. Kéo dữ liệu mới nhất từ API + CafeF rồi chạy toàn bộ pipeline
uv run python main.py --mode live

# 4. Mở Web Dashboard 5 Tabs (Thu thập -> EDA/Đồ thị -> ML/SOTA -> T+2.5 -> Khuyến nghị)
uv run streamlit run src/dashboard/app.py
```

> **Lưu ý**: `data/processed/` là artifact tái lập được (đã đưa vào `.gitignore`) — sau khi clone repo, hãy chạy bước 2 trước khi mở dashboard lần đầu.

---

## 4. Tài Liệu Chính

- **Phân hệ đã hoàn thành**:
  - Phân hệ 01 (Ingestion): [docs/modules/01-ingestion.md](docs/modules/01-ingestion.md) | [notebooks/01_data_crawling.ipynb](notebooks/01_data_crawling.ipynb)
  - Phân hệ 02 (Processing, PCA & PageRank): [docs/modules/02-processing.md](docs/modules/02-processing.md) | [notebooks/02_eda_and_graph.ipynb](notebooks/02_eda_and_graph.ipynb)
  - Phân hệ 03 (Modeling & SOTA): [docs/modules/03-modeling.md](docs/modules/03-modeling.md) | [notebooks/03_modeling_sota.ipynb](notebooks/03_modeling_sota.ipynb)
  - Phân hệ 04 (Backtesting & T+3 Simulation): [docs/modules/04-backtesting.md](docs/modules/04-backtesting.md) | [notebooks/04_backtest_sim.ipynb](notebooks/04_backtest_sim.ipynb)
  - Phân hệ 05 (Dashboard & Automation): [docs/modules/05-dashboard.md](docs/modules/05-dashboard.md) | Web App `src/dashboard/app.py` | Pipeline `main.py`
- **Báo cáo & Slide**: [report_outline.md](docs/report_outline.md) (PDF 6 chương) | [slide_outline.md](docs/slide_outline.md) (bảo vệ 15 phút)
- **Kiến trúc & Hợp đồng**: [API_CONTRACTS.md](docs/architecture/API_CONTRACTS.md) | [PLAN.md](docs/architecture/PLAN.md) | [FLOW.md](docs/architecture/FLOW.md) | [SOTA_PAPERS.md](docs/architecture/SOTA_PAPERS.md)
- **Checklists triển khai**: [CHECKLIST.md](docs/checklists/CHECKLIST.md) (`CHECKLIST-A` → `CHECKLIST-E`)
