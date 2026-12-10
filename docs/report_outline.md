# Báo Cáo Đồ Án — Khung Tổng Hợp PDF 6 Chương (`docs/report_outline.md`)

> **Phân hệ sở hữu**: Người E (biên tập tổng hợp nội dung từ 4 Notebook của A, B, C, D).  
> **Độ dài mục tiêu**: 20–25 trang A4 (không tính trang bìa, mục lục, phụ lục).  
> **Nguồn nội dung**: `notebooks/01..04_*.ipynb`, `docs/modules/01..05-*.md`, `docs/architecture/SOTA_PAPERS.md` và các biểu đồ từ Streamlit Dashboard 5 Tabs.

---

## Chương 1: Phát Biểu Bài Toán & Tổng Quan Hệ Thống *(Người E — ~2,5 trang)*

- 1.1. Bối cảnh: thị trường chứng khoán Việt Nam (HOSE, rổ VN30), nhu cầu hỗ trợ ra quyết định đầu tư định lượng.
- 1.2. Phát biểu bài toán: dự báo tỷ suất sinh lời kỳ hạn 10 phiên (`target_return_10d`) và phân loại xu hướng vượt ngưỡng phí (`target_class`, ngưỡng +1.5%), input là 34 đặc trưng đa nguồn.
- 1.3. Quy trình Khoa học Dữ liệu khép kín (khớp bài giảng L1): `Thu thập → Tích hợp & Làm sạch → Khám phá & Đồ thị → Học máy & SOTA → Mô phỏng & Triển khai` — kèm sơ đồ tổng thể 5 tầng (trích `docs/architecture/FLOW.md`).
- 1.4. Đóng góp chính của nhóm: (1) bộ dữ liệu đa nguồn tự thu thập 2019–2026, (2) đối sánh 2 bài báo SOTA quốc tế nghiên cứu trên thị trường VN, (3) mô phỏng giao dịch đúng quy định T+2.5 kèm phí & thuế thật, (4) Web App Streamlit 5 Tabs.

## Chương 2: Thu Thập Dữ Liệu Đa Nguồn, Web Crawling & Tiền Xử Lý *(Người A & B — ~5 trang)*

- 2.1. Nguồn 1 — Giá OHLCV 30 mã VN30 + VN-Index từ API Entrade/DNSE (60.385 bản ghi, 2019–2026).
- 2.2. Nguồn 2 — Web Scraper CafeF bằng `BeautifulSoup4` (28.828 bài): xoay User-Agent, jitter delay, exponential backoff, đồng bộ gia tăng theo watermark SQLite; dời tin đăng sau 14:45 & cuối tuần/lễ về phiên kế tiếp.
- 2.3. Nguồn 3 — Vĩ mô: VN-Index reindex đủ 1.968 phiên + `ffill`, tỷ giá USD/VND (Yahoo Finance), lãi suất tái cấp vốn SBV theo từng Quyết định chính thức.
- 2.4. Phân tích cảm xúc tin tức tiếng Việt bằng LLM Knowledge Distillation: kho nhãn vàng 4.917 tiêu đề → `TfidfVectorizer + LogisticRegression` chỉ fit `<= 2023-12-31` (leak-free), Accuracy out-of-time 83.90%.
- 2.5. Tích hợp & làm sạch: merge theo khóa `(date, ticker)`, xử lý khuyết thiếu forward-fill, clip ngoại lai ±15%, 25+ đặc trưng kỹ thuật không đơn vị.
- *Minh chứng*: Notebook 01 & 02, Tab 1 Dashboard.

## Chương 3: Phân Tích Khám Phá (EDA), Phân Cụm PCA/K-Means & Đồ Thị PageRank *(Người B — ~4 trang)*

- 3.1. Thống kê mô tả: phân phối lợi nhuận đuôi dày (fat-tailed), skewness & kurtosis theo ngành.
- 3.2. Giảm chiều PCA & phân cụm K-Means (K=4): mặt phẳng `pca_1 × pca_2` của 30 mã VN30 theo rủi ro – lợi nhuận – Sharpe lịch sử, chỉ tính trên dữ liệu `<= 2024-12-31`.
- 3.3. Phân tích liên kết (Link Analysis): đồ thị tương quan Pearson ≥ 0.6, thuật toán PageRank & Degree Centrality chỉ ra cổ phiếu trung tâm dẫn dắt thị trường.
- 3.4. Phát hiện mùa vụ theo Quý/Tháng (khớp phát hiện của paper PLOS ONE 2025 về Quý 1 Tết âm lịch).
- *Minh chứng*: Notebook 02, Tab 2 Dashboard (Scatter PCA + Network Graph).

## Chương 4: Mô Hình Hóa Học Máy & Đối Sánh 2 Bài Báo SOTA *(Người C — ~5 trang)*

- 4.1. Chiến lược chia Temporal Split chống look-ahead: `train <= 2023-12-31` (purge 10 phiên cuối), `validation = 2024`, `test >= 2025-01-01`; Imputer/Scaler chỉ fit trên train.
- 4.2. Nhánh Regression (3 mô hình: Linear/RF/LightGBM) — đo `RMSE, MAE, sMAPE, R², Pearson`.
- 4.3. Nhánh Classification (5 mô hình: Logistic/DT/RF/LightGBM/MLP) — đo `Accuracy, Precision@0.50/0.55, Recall, F1, ROC-AUC`.
- 4.4. Bảng đối sánh thực nghiệm với **PLOS ONE (2025)** [DOI: 10.1371/journal.pone.0332154] và trích dẫn **Nature Portfolio (2024)** [DOI: 10.1057/s41599-024-02807-x] ở Related Work; phân tích hạn chế dự báo mức giá tuyệt đối (biên độ ±7%) và cách nhóm khắc phục.
- 4.5. Feature Importance từ RF & LightGBM: nhóm đặc trưng kỹ thuật / vĩ mô / cảm xúc / mùa vụ.
- *Minh chứng*: Notebook 03, Tab 3 Dashboard (bảng benchmark + Top 15 importance).

## Chương 5: Tinh Chỉnh Ngưỡng & Mô Phỏng Giao Dịch Thực Tế T+2.5 *(Người D — ~4 trang)*

- 5.1. Threshold Tuning trên validation 2024 (đã purge 10 phiên cuối): quét ngưỡng 0.50 → 0.70, phân tích trade-off `Precision ↔ Số lệnh/ngày ↔ CAGR`, chọn model quán quân & τ*.
- 5.2. Engine backtest chuẩn HOSE: khớp mua `open_{t+1}`, khóa bán tối thiểu T+3 (xấp xỉ bảo thủ T+2.5), phí 0.15%/chiều + thuế bán 0.10%, tối đa 10 vị thế, stop-loss −7% / take-profit +15%.
- 5.3. So sánh 6 chiến lược trên tập test 2025–2026: SBV Savings, Buy & Hold VN-Index, Equal-Weight VN30, RF Rule, MLP SOTA, Best-Model Top-3 — bảng `CAGR, Sharpe, Sortino, Max Drawdown, Win Rate`.
- 5.4. Phân tích Equity Curve & Underwater Drawdown so với VN-Index.
- *Minh chứng*: Notebook 04, Tab 4 Dashboard (slider tương tác + equity curve).

## Chương 6: Kiến Trúc Web App, Khó Khăn & Kết Luận *(Người E — ~3 trang)*

- 6.1. Kiến trúc triển khai Streamlit 5 Tabs + pipeline tự động 3 chế độ (`mock/offline/live`) — sơ đồ từ `docs/modules/05-dashboard.md`.
- 6.2. Cơ chế Mock Data Bootstrap theo Schema-First giúp 5 thành viên code song song không nghẽn cổ chai.
- 6.3. Khó khăn & cách khắc phục: chống look-ahead xuyên suốt 5 tầng, telemetry/định dạng dữ liệu thời gian thực, xử lý khi phân hệ thượng nguồn chưa merge (fallback mềm dẻo).
- 6.4. Hạn chế của hệ thống (survivorship bias rổ VN30 cố định, sentiment từ tiêu đề chưa đầy đủ văn cảnh) & hướng phát triển (cập nhật rổ VN30 động, mô hình deep learning chuỗi thời gian, cảnh báo thời gian thực).

---

## Phụ Lục (không tính số trang)

- Phụ lục A: Hướng dẫn cài đặt & tái lập (`uv sync`, `main.py --mode offline`, `streamlit run`).
- Phụ lục B: Đặc tả hợp đồng dữ liệu `API_CONTRACTS.md` (trích 9 bảng).
- Phụ lục C: Danh sách hình ảnh (trích từ 4 Notebook & 5 Tabs Dashboard).
- Phụ lục D: Phân công đóng góp của 5 thành viên.
