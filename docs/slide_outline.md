# Slide Bảo Vệ Đồ Án — Khung Thuyết Trình 15 Phút (`docs/slide_outline.md`)

> **Phân hệ sở hữu**: Người E (tổng hợp khung slide cho cả nhóm).  
> **Thời lượng**: 15 phút thuyết trình + 5 phút hỏi đáp — mỗi thành viên trình bày đúng **3 phút** về phân hệ mình phụ trách.  
> **Nguyên tắc**: mỗi slide 1 thông điệp chính; biểu đồ lấy trực tiếp từ Dashboard/Notebook; số liệu lấy từ `data/processed/` thật.

---

## Phần Mở Đầu (2 slide — Người E, 1,5 phút)

| # | Slide | Nội dung chính |
|---|---|---|
| 1 | Trang bìa | Tên đồ án, 5 thành viên, môn IT4930, ảnh chụp Dashboard 5 Tabs. |
| 2 | Bài toán & Ý nghĩa | Rổ VN30 + VN-Index 2019–2026; dự báo lợi nhuận 10 phiên & tín hiệu mua vượt ngưỡng phí; sản phẩm hỗ trợ ra quyết định định lượng. |

## Phần 1 — Thu Thập Dữ Liệu Đa Nguồn (3 slide — Người A, 3 phút)

| # | Slide | Nội dung chính |
|---|---|---|
| 3 | Kiến trúc 3 nguồn | Entrade OHLCV (60.385 bản ghi) + Scraper CafeF (28.828 tin, BeautifulSoup4, anti-ban) + Vĩ mô (USD/VND, SBV). |
| 4 | Web Crawling chi tiết | Sơ đồ incremental watermark sync SQLite; dời tin sau 14:45 & lễ/Tết về phiên kế tiếp. |
| 5 | Sentiment tiếng Việt | LLM Knowledge Distillation → TF-IDF + LogisticRegression leak-free; Accuracy out-of-time 83,90%. Demo Tab 1 (nến + bảng tin màu cảm xúc). |

## Phần 2 — EDA, Phân Cụm & Đồ Thị Liên Kết (2 slide — Người B, 3 phút)

| # | Slide | Nội dung chính |
|---|---|---|
| 6 | PCA & K-Means | Mặt phẳng PCA 4 cụm 30 mã VN30 (chỉ dùng dữ liệu ≤ 2024-12-31); gọi tên đặc trưng từng cụm. |
| 7 | PageRank & Mạng lưới | Đồ thị tương quan ≥ 0.6; top mã dẫn dắt thị trường; phát hiện mùa vụ Quý 1. Demo Tab 2. |

## Phần 3 — Học Máy & Đối Sánh SOTA (3 slide — Người C, 3 phút)

| # | Slide | Nội dung chính |
|---|---|---|
| 8 | Thiết kế thí nghiệm | Temporal Split (train ≤ 2023, val 2024, test ≥ 2025) + purge 10 phiên; Imputer/Scaler chỉ fit train. |
| 9 | Kết quả 8 mô hình | Bảng benchmark Regression (RMSE/MAE/sMAPE) & Classification (Precision/F1/ROC-AUC). |
| 10 | Đối sánh bài báo | So sánh trực tiếp PLOS ONE 2025 (GBT tốt nhất khi có Feature Engineering) & Nature 2024; Feature Importance top 15. Demo Tab 3. |

## Phần 4 — Mô Phỏng Giao Dịch T+2.5 (3 slide — Người D, 3 phút)

| # | Slide | Nội dung chính |
|---|---|---|
| 11 | Threshold Tuning | Biểu đồ trade-off Precision ↔ số lệnh/ngày ↔ CAGR trên validation; cách chọn model quán quân & τ*. |
| 12 | Engine backtest HOSE | Khớp `open_{t+1}`, khóa T+3, phí 0,15% + thuế 0,10%, max 10 slot, SL −7% / TP +15%. |
| 13 | Kết quả 6 chiến lược | Bảng CAGR/Sharpe/Max Drawdown/Win Rate; Equity Curve vs VN-Index. Demo Tab 4 — mời hội đồng kéo slider. |

## Phần Kết (2 slide — Người E, 1,5 phút)

| # | Slide | Nội dung chính |
|---|---|---|
| 14 | Demo nhanh & Khuyến nghị hôm nay | Chạy `main.py --mode offline` (< 40 giây); Tab 5 Top-3 khuyến nghị phiên mới nhất kèm giá cắt lỗ/chốt lời. |
| 15 | Kết luận & Hướng phát triển | Đóng góp chính; hạn chế (survivorship bias); hướng phát triển (VN30 động, deep learning, real-time); lời cảm ơn. |

---

## Checklist Chuẩn Bị Trước Ngày Bảo Vệ

- [ ] Chạy sẵn `uv run python main.py --mode offline` để dữ liệu thật mới nhất.
- [ ] Mở sẵn Dashboard (`uv run streamlit run src/dashboard/app.py`) ở chế độ toàn màn hình.
- [ ] Chuẩn bị fallback offline: nếu hội trường mất mạng, mọi thứ chạy từ `data/raw/` (chế độ `--mode offline`).
- [ ] Rehearse đồng hồ: mỗi người đúng 3 phút, tổng ≤ 15 phút.
- [ ] Chuẩn bị câu hỏi dự kiến: chống look-ahead thế nào? Vì sao dùng T+3 thay T+2? Mô hình nào tốt nhất và vì sao?
