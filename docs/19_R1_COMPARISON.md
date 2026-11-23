# R1: So sánh kết quả của nhóm với Table 1 và Table 2 của paper

Viết theo mục 5 của [Yeu_cau_Experimental_Reproduction.md](../../Yeu_cau_Experimental_Reproduction.md): 5.1 so sánh cạnh nhau kèm độ lệch tương đối, 5.2 phân tích độ lệch, 5.3 so sánh với code gốc. Phân tích chi tiết, các thí nghiệm kiểm chứng và script tái lập nằm ở [18_RESULT_GAP_ANALYSIS.md](18_RESULT_GAP_ANALYSIS.md); tài liệu này chọn lọc những gì đưa vào slide.

---

## 0. R1 là gì và đã chạy gì

**R1** = so sánh 6 chiến lược (No Curriculum, DDCL-Density, DDCL-Point, Self-Paced, SP DDCL-Density, SP DDCL-Point) ở mô hình đơn, 200 epoch, 30 lần chạy, chia 70/20/10: tức Table 1 (6 tập cũ) và Table 2 (4 tập mới) của Dynamic DDCL.

| Mục | Giá trị |
|---|---|
| Phạm vi | Full scope: 10 tập × 6 chiến lược × 30 seed = **1800 lần chạy**, thư mục [`outputs/single_model/`](../outputs/single_model/) (tên run `<tập>_<chiến lược>_s<seed>`) |
| Tập cốt lõi của phần cá nhân | Haberman, New-Thyroid, Banknote (540 lần chạy). Bảy tập còn lại đã có số liệu nhưng người phụ trách trong nhóm chưa xác nhận (xem [PROGRESS.md](../PROGRESS.md)) |
| Dữ liệu | Hugging Face `KieranTuVanKhoi/dynamic-ddcl-benchmarks`, revision `7cd02420…`, nạp bằng code và kiểm checksum (doc 02) |
| Chia dữ liệu | Stratified 70/20/10, lưu theo `row_id` cho từng seed 0–29; mọi chiến lược dùng cùng split và cùng khởi tạo trọng số |
| Mô hình | MLP (64, 32), ReLU, không dropout, Adam lr 0.001, batch 32; SPL λ 0.4 → 0.6, hệ số 1.1 |
| Môi trường | Windows x86_64, Python 3.11.9, PyTorch 2.5.1, CPU ([ENVIRONMENT_STATUS.md](../ENVIRONMENT_STATUS.md)) |
| Chỉ số | Accuracy trên test, mô hình ở epoch cuối, đánh giá đúng một lần mỗi lần chạy |
| Số liệu tổng hợp | [`outputs/r1_summary.csv`](../outputs/r1_summary.csv) |

**Trạng thái W&B (chưa đạt yêu cầu mục 4).** Các lần chạy R1 hiện ghi ở chế độ `offline` hoặc `disabled` (`wandb_url.txt` trong từng thư mục run), nên **chưa có đường link W&B công khai** cho từng số. Dữ liệu từng epoch vẫn đầy đủ trong `trace.jsonl` và `metrics.json` của mỗi run. Việc còn lại là đồng bộ bằng [`tools/wandb/sync_wandb.py`](../tools/wandb/sync_wandb.py) và điền bảng ánh xạ vào README; trước đó, mỗi số trong slide chỉ trích được theo tên thư mục run chứ chưa theo link W&B.

---

## 1. So sánh cạnh nhau (yêu cầu 5.1)

**Cách đọc.** Δ = nhóm − paper (điểm %). Độ lệch tương đối = Δ / paper. σ là độ lệch chuẩn tổng thể (`ddof=0`) ở cả hai bên. Số paper lấy từ Table 1 (trang 8) và Table 2 (trang 9) của `dynamic-ddcl.pdf`.

**Cột kiểm định.** Welch t-test hai mẫu độc lập, phương sai không bằng nhau, tính từ (trung bình, σ, n = 30) của hai bên; H₀: trung bình thật bằng nhau; hai phía. `t` = (nhóm − paper) / √(σ²_nhóm/30 + σ²_paper/30); `df` theo Welch–Satterthwaite; `p` là giá trị p thô của từng ô; `p (Holm)` là p sau hiệu chỉnh Holm trên cả 60 phép thử (**in đậm** khi < 0.05).

**Cách dùng dấu \*.** Cột **Đáng xem xét** đánh \* khi p thô < 0.05. Đây là **dấu hiệu thăm dò** để chọn chỗ cần phân tích tiếp, **không phải kết luận**: chạy 60 phép thử thì kỳ vọng khoảng 3 ô vượt ngưỡng chỉ do tình cờ. Ô vừa có \* vừa có p Holm in đậm là chỗ đáng tin hơn cả. Kiểm định chỉ so hai quy trình đánh giá, không nói chiến lược nào tốt hơn (xem §2). p thô tái hiện đúng `outputs/gap_analysis/welch.csv`.

### 1.1 Tóm tắt theo tập

| Tập | Δ trung bình | Δ tuyệt đối trung bình | Độ lệch tương đối lớn nhất | Chiến lược cao nhất: paper | Chiến lược cao nhất: nhóm |
|---|---|---|---|---|---|
| Haberman's Survival | +4.00 | 4.00 | 8.29% (No Curriculum) | DDCL-Density | DDCL-Density |
| New-Thyroid | +0.96 | 1.18 | 2.66% (No Curriculum) | SP DDCL-Density | Self-Paced |
| Banknote | +0.09 | 0.09 | 0.12% (No Curriculum) | DDCL-Point | No Curriculum |
| Breast Cancer Wisconsin (D) | -0.26 | 0.41 | 0.85% (SP DDCL-Point) | DDCL-Point | DDCL-Point |
| Cancer | +0.12 | 0.57 | 1.50% (No Curriculum) | DDCL-Density | No Curriculum |
| Liver Disorder | -1.20 | 1.20 | 4.16% (SP DDCL-Point) | SP DDCL-Point | DDCL-Point |
| Pima Indians Diabetes | -0.39 | 0.60 | 1.95% (SP DDCL-Density) | DDCL-Density | DDCL-Density |
| ISOLET | -0.82 | 0.82 | 1.00% (DDCL-Density) | DDCL-Density | SP DDCL-Density |
| Optical Digits | -0.32 | 0.32 | 0.75% (SP DDCL-Density) | SP DDCL-Density | No Curriculum |
| Clean1 | +0.46 | 0.72 | 1.53% (No Curriculum) | SP DDCL-Point | SP DDCL-Density |

Toàn bộ 60 ô: Δ tuyệt đối trung bình 0.99 điểm; độ lệch tương đối tuyệt đối trung bình 1.29%, trung vị 0.70%, lớn nhất 8.29%. 14 ô \* (p thô < 0.05, đáng xem xét), trong đó 7 ô vẫn có p Holm < 0.05 (in đậm).

### 1.2 Toàn bộ 60 ô

| Tập (bảng paper) | Chiến lược | Paper (TB ± σ) | Nhóm (TB ± σ) | Δ (điểm %) | Độ lệch tương đối | t | df | p | p (Holm) | Đáng xem xét |
|---|---|---|---|---|---|---|---|---|---|---|
| Haberman's Survival (T1) | No Curriculum | 65.833 ± 8.898 | 71.29 ± 6.36 | +5.46 | +8.29% | +2.73 | 52.5 | 0.009 | 0.453 | \* |
|  | DDCL-Density | 69.167 ± 10.353 | 72.47 ± 7.34 | +3.30 | +4.78% | +1.43 | 52.3 | 0.160 | 1.000 |  |
|  | DDCL-Point | 67.222 ± 9.424 | 72.15 ± 7.09 | +4.93 | +7.33% | +2.29 | 53.9 | 0.026 | 1.000 | \* |
|  | Self-Paced | 64.861 ± 8.785 | 69.57 ± 6.75 | +4.71 | +7.26% | +2.33 | 54.4 | 0.024 | 1.000 | \* |
|  | SP DDCL-Density | 69.028 ± 10.741 | 71.51 ± 5.65 | +2.48 | +3.60% | +1.12 | 43.9 | 0.269 | 1.000 |  |
|  | SP DDCL-Point | 68.056 ± 10.054 | 71.18 ± 5.58 | +3.12 | +4.59% | +1.49 | 45.3 | 0.144 | 1.000 |  |
| New-Thyroid (T1) | No Curriculum | 93.137 ± 5.280 | 95.61 ± 4.31 | +2.47 | +2.66% | +1.99 | 55.8 | 0.052 | 1.000 |  |
|  | DDCL-Density | 95.490 ± 5.409 | 95.30 ± 4.31 | -0.19 | -0.20% | -0.15 | 55.2 | 0.881 | 1.000 |  |
|  | DDCL-Point | 94.118 ± 5.683 | 95.15 ± 4.68 | +1.03 | +1.10% | +0.77 | 55.9 | 0.446 | 1.000 |  |
|  | Self-Paced | 94.902 ± 4.488 | 95.76 ± 4.05 | +0.86 | +0.90% | +0.78 | 57.4 | 0.440 | 1.000 |  |
|  | SP DDCL-Density | 96.078 ± 4.882 | 95.61 ± 4.62 | -0.47 | -0.49% | -0.38 | 57.8 | 0.704 | 1.000 |  |
|  | SP DDCL-Point | 93.725 ± 6.609 | 95.76 ± 3.88 | +2.04 | +2.17% | +1.45 | 46.9 | 0.153 | 1.000 |  |
| Banknote (T2) | No Curriculum | 99.879 ± 0.309 | 100.00 ± 0.00 | +0.12 | +0.12% | +2.14 | 29.0 | 0.040 | 1.000 | \* |
|  | DDCL-Density | 99.913 ± 0.261 | 100.00 ± 0.00 | +0.09 | +0.09% | +1.83 | 29.0 | 0.078 | 1.000 |  |
|  | DDCL-Point | 99.942 ± 0.217 | 100.00 ± 0.00 | +0.06 | +0.06% | +1.46 | 29.0 | 0.154 | 1.000 |  |
|  | Self-Paced | 99.939 ± 0.227 | 100.00 ± 0.00 | +0.06 | +0.06% | +1.47 | 29.0 | 0.152 | 1.000 |  |
|  | SP DDCL-Density | 99.884 ± 0.296 | 100.00 ± 0.00 | +0.12 | +0.12% | +2.15 | 29.0 | 0.040 | 1.000 | \* |
|  | SP DDCL-Point | 99.884 ± 0.371 | 100.00 ± 0.00 | +0.12 | +0.12% | +1.71 | 29.0 | 0.097 | 1.000 |  |
| Breast Cancer Wisconsin (D) (T1) | No Curriculum | 96.232 ± 2.442 | 96.43 ± 2.15 | +0.20 | +0.21% | +0.33 | 57.1 | 0.740 | 1.000 |  |
|  | DDCL-Density | 96.594 ± 2.673 | 96.49 ± 2.12 | -0.10 | -0.11% | -0.17 | 55.1 | 0.868 | 1.000 |  |
|  | DDCL-Point | 97.319 ± 2.953 | 96.55 ± 2.10 | -0.77 | -0.79% | -1.16 | 52.4 | 0.250 | 1.000 |  |
|  | Self-Paced | 96.304 ± 2.185 | 96.55 ± 2.10 | +0.25 | +0.26% | +0.44 | 57.9 | 0.658 | 1.000 |  |
|  | SP DDCL-Density | 96.739 ± 3.062 | 96.43 ± 2.24 | -0.31 | -0.32% | -0.45 | 53.1 | 0.657 | 1.000 |  |
|  | SP DDCL-Point | 97.319 ± 2.293 | 96.49 ± 2.26 | -0.83 | -0.85% | -1.41 | 58.0 | 0.164 | 1.000 |  |
| Cancer (T1) | No Curriculum | 94.955 ± 3.993 | 96.38 ± 2.20 | +1.42 | +1.50% | +1.71 | 45.1 | 0.094 | 1.000 |  |
|  | DDCL-Density | 96.852 ± 2.658 | 96.38 ± 1.97 | -0.47 | -0.49% | -0.78 | 53.5 | 0.438 | 1.000 |  |
|  | DDCL-Point | 96.574 ± 3.100 | 96.38 ± 2.05 | -0.19 | -0.20% | -0.29 | 50.3 | 0.776 | 1.000 |  |
|  | Self-Paced | 95.586 ± 3.789 | 96.23 ± 2.44 | +0.64 | +0.67% | +0.78 | 49.5 | 0.438 | 1.000 |  |
|  | SP DDCL-Density | 96.204 ± 2.999 | 96.09 ± 2.34 | -0.11 | -0.12% | -0.16 | 54.8 | 0.870 | 1.000 |  |
|  | SP DDCL-Point | 96.667 ± 2.526 | 96.09 ± 2.05 | -0.58 | -0.60% | -0.97 | 55.6 | 0.336 | 1.000 |  |
| Liver Disorder (T1) | No Curriculum | 69.048 ± 6.477 | 68.10 ± 6.96 | -0.95 | -1.37% | -0.55 | 57.7 | 0.587 | 1.000 |  |
|  | DDCL-Density | 68.214 ± 9.052 | 68.10 ± 8.05 | -0.11 | -0.17% | -0.05 | 57.2 | 0.959 | 1.000 |  |
|  | DDCL-Point | 69.524 ± 6.098 | 68.29 ± 6.86 | -1.23 | -1.77% | -0.74 | 57.2 | 0.465 | 1.000 |  |
|  | Self-Paced | 68.095 ± 8.347 | 67.14 ± 6.34 | -0.95 | -1.40% | -0.50 | 54.1 | 0.620 | 1.000 |  |
|  | SP DDCL-Density | 69.048 ± 9.237 | 68.00 ± 7.28 | -1.05 | -1.52% | -0.49 | 55.0 | 0.627 | 1.000 |  |
|  | SP DDCL-Point | 69.762 ± 8.337 | 66.86 ± 7.10 | -2.90 | -4.16% | -1.45 | 56.6 | 0.152 | 1.000 |  |
| Pima Indians Diabetes (T1) | No Curriculum | 71.803 ± 6.658 | 71.73 ± 5.73 | -0.07 | -0.10% | -0.05 | 56.7 | 0.964 | 1.000 |  |
|  | DDCL-Density | 72.732 ± 5.933 | 72.51 ± 5.35 | -0.22 | -0.31% | -0.15 | 57.4 | 0.880 | 1.000 |  |
|  | DDCL-Point | 71.803 ± 5.460 | 72.16 ± 4.73 | +0.36 | +0.50% | +0.27 | 56.8 | 0.788 | 1.000 |  |
|  | Self-Paced | 70.929 ± 5.131 | 71.21 ± 6.03 | +0.28 | +0.40% | +0.19 | 56.6 | 0.847 | 1.000 |  |
|  | SP DDCL-Density | 72.186 ± 6.468 | 70.78 ± 5.78 | -1.41 | -1.95% | -0.89 | 57.3 | 0.378 | 1.000 |  |
|  | SP DDCL-Point | 72.350 ± 5.967 | 71.08 ± 5.56 | -1.27 | -1.76% | -0.85 | 57.7 | 0.397 | 1.000 |  |
| ISOLET (T2) | No Curriculum | 96.232 ± 0.464 | 95.34 ± 0.58 | -0.89 | -0.93% | -6.58 | 55.3 | <0.001 | **<0.001** | \* |
|  | DDCL-Density | 96.283 ± 0.872 | 95.32 ± 0.73 | -0.96 | -1.00% | -4.64 | 56.3 | <0.001 | **0.001** | \* |
|  | DDCL-Point | 96.162 ± 0.495 | 95.24 ± 0.86 | -0.92 | -0.96% | -5.09 | 46.3 | <0.001 | **<0.001** | \* |
|  | Self-Paced | 95.912 ± 0.654 | 95.21 ± 0.65 | -0.70 | -0.73% | -4.17 | 58.0 | <0.001 | **0.006** | \* |
|  | SP DDCL-Density | 96.121 ± 0.738 | 95.41 ± 0.69 | -0.71 | -0.74% | -3.85 | 57.7 | <0.001 | **0.016** | \* |
|  | SP DDCL-Point | 96.040 ± 0.752 | 95.32 ± 0.66 | -0.72 | -0.75% | -3.94 | 57.0 | <0.001 | **0.013** | \* |
| Optical Digits (T2) | No Curriculum | 98.170 ± 0.790 | 98.15 ± 0.61 | -0.02 | -0.02% | -0.11 | 54.5 | 0.913 | 1.000 |  |
|  | DDCL-Density | 98.235 ± 0.703 | 98.12 ± 0.64 | -0.11 | -0.12% | -0.66 | 57.5 | 0.510 | 1.000 |  |
|  | DDCL-Point | 98.257 ± 0.696 | 98.09 ± 0.61 | -0.17 | -0.17% | -0.99 | 57.0 | 0.327 | 1.000 |  |
|  | Self-Paced | 98.344 ± 0.701 | 97.92 ± 0.86 | -0.42 | -0.43% | -2.09 | 55.7 | 0.041 | 1.000 | \* |
|  | SP DDCL-Density | 98.355 ± 0.711 | 97.62 ± 0.80 | -0.73 | -0.75% | -3.76 | 57.2 | <0.001 | **0.022** | \* |
|  | SP DDCL-Point | 98.169 ± 0.822 | 97.73 ± 0.77 | -0.44 | -0.45% | -2.13 | 57.8 | 0.037 | 1.000 | \* |
| Clean1 (T2) | No Curriculum | 91.316 ± 4.359 | 92.71 ± 3.76 | +1.39 | +1.53% | +1.33 | 56.8 | 0.190 | 1.000 |  |
|  | DDCL-Density | 91.966 ± 5.489 | 92.50 ± 4.08 | +0.53 | +0.58% | +0.43 | 53.6 | 0.671 | 1.000 |  |
|  | DDCL-Point | 92.393 ± 5.063 | 92.99 ± 3.97 | +0.60 | +0.65% | +0.51 | 54.9 | 0.613 | 1.000 |  |
|  | Self-Paced | 92.456 ± 3.946 | 92.57 ± 3.90 | +0.11 | +0.12% | +0.11 | 58.0 | 0.911 | 1.000 |  |
|  | SP DDCL-Density | 92.222 ± 4.160 | 93.12 ± 4.27 | +0.90 | +0.97% | +0.83 | 58.0 | 0.413 | 1.000 |  |
|  | SP DDCL-Point | 93.846 ± 3.077 | 93.06 ± 4.00 | -0.79 | -0.84% | -0.85 | 54.4 | 0.397 | 1.000 |  |

### 1.3 Điều rút ra từ bảng

1. **Độ lệch nhỏ.** Trung vị 0.70%, trung bình 1.29%. Chỉ Haberman vượt 3% (cao hơn paper 2.5–5.5 điểm ở cả 6 chiến lược); Liver SP DDCL-Point thấp hơn 4.2% (−2.9 điểm, không có ý nghĩa).
2. **14/60 ô đáng xem xét (\*, p thô < 0.05), trong đó 7 ô vững sau Holm:** cả 6 chiến lược của ISOLET (thấp hơn 0.7–1.0 điểm) và Optical Digits SP DDCL-Density (−0.74). 7 ô còn lại (Haberman 3, Optical 2, Banknote 2) chỉ ở mức thăm dò và đều đã có giải thích (doc 18 §3.3, §3.6; Banknote chỉ chênh 0.12 điểm). Các ô khác nằm trong mức dao động của giao thức đánh giá (doc 18 §3.1).
3. **Chiến lược tốt nhất của mỗi tập chỉ trùng ở 3/10 tập** (Haberman, Breast Cancer, Pima). Banknote nhóm đạt 100.00% ở cả 6 chiến lược nên không có chiến lược tốt nhất. Ở paper, khoảng chênh giữa 6 chiến lược cũng không tập nào vượt mức nhiễu (doc 18 §3.1), nên "tốt nhất" ở cả hai bên đều không có ý nghĩa thống kê.
4. **Cùng hướng, khác độ lớn ở σ:** σ của nhóm thấp hơn paper ở hầu hết tập (ví dụ Haberman 6.4 so với 9.7) vì test 10% phân tầng so với khoảng 8% không phân tầng (§2, nguyên nhân 1).

---

## 2. Phân tích độ lệch (yêu cầu 5.2)

Mỗi nguyên nhân dưới đây có lý thuyết và thí nghiệm kiểm chứng ở doc 18 (cột "Chi tiết").

| # | Nguyên nhân | Lý thuyết | Bằng chứng thực nghiệm | Ô bị ảnh hưởng | Chi tiết |
|---|---|---|---|---|---|
| 1 | **Giao thức đánh giá**: paper chia test khoảng 8% (17–61 mẫu ở 6 tập nhỏ), không phân tầng, không seed; nhóm dùng 10% phân tầng, seed 0–29 | σ của accuracy một lần chạy ≈ √(p(1−p)/n_test) | σ nhị thức khớp σ trong paper (Haberman 9.57 so với 9.71; New-Thyroid 5.49 so với 5.39); khoảng chênh 6 chiến lược trong paper không vượt mức nhiễu ở cả 10 tập (P ≥ 0.20) | Toàn bộ; quyết định việc ô nào có ý nghĩa | §3.1 |
| 2 | **Kiến trúc**: tác giả tinh chỉnh theo từng tập (Haberman 352-512-16-16-16 dropout 0.1), nhóm cố định (64, 32) | Mạng lớn trên 3 đặc trưng và ~220 mẫu khớp nhiễu nhãn | Chạy pipeline nhóm với kiến trúc tác giả: Haberman còn 64.8–67.3% (paper 64.9–69.2%), loss train giảm một nửa | Haberman (+2.5 đến +5.5) | §3.3 |
| 3 | **Phiên bản dữ liệu ISOLET**: tác giả 6238 dòng, nhóm 7797 | Thêm dữ liệu thường tăng accuracy | 6238 dòng: −1.11 điểm (p = 0.049); kiến trúc tác giả: +1.0; hai yếu tố bù trừ | ISOLET | §3.4 |
| 4 | **SPL của nhóm tốn thêm bước**: lọc batch thật và replay, ≈1.7–2× bước tối ưu | Mạng không regularisation overfit khi huấn luyện lâu hơn | Optical: No Curriculum 370 epoch (cùng ngân sách bước) thấp hơn 200 epoch 0.65 điểm; khi cân bước, SP-Density − No Curriculum = −0.05 (p = 0.91) | Optical SPL (−0.4 đến −0.7) | §3.6 |
| 5 | **Table 1 ghép hai đợt chạy**: ba dòng tô xám lấy nguyên từ bài Static | Chú thích Table 1: "shaded rows represent results from [16]" | Ba dòng đầu của Table 1 trùng từng chữ số với Table 2 của `static-ddcl.pdf` | So sánh SPL với curriculum tĩnh ở 6 tập cũ | §3.2 |
| 6 | **Khởi tạo ngẫu nhiên và seed**: paper không đặt seed (mỗi lần chạy một split và một khởi tạo khác); nhóm cố định seed và dùng cùng split cho 6 chiến lược | Cùng split và cùng khởi tạo cho phép so sánh ghép cặp, loại phương sai chia dữ liệu | Với seed cố định, nhóm kiểm định ghép cặp: 2/50 ô khác No Curriculum có ý nghĩa sau Holm (cả hai ở Optical, đều thấp hơn) | σ nhóm nhỏ hơn paper; thứ tự chiến lược | §3.1, doc 18 mục B |
| 7 | **Thư viện**: paper dùng TensorFlow 2.17 / Keras 3 (README tác giả), nhóm PyTorch 2.5.1 | Mặc định khác nhau: khởi tạo trọng số (Glorot uniform của Keras Dense, Kaiming của nhóm), epsilon của Adam (1e-7 so với 1e-8) | **Chưa kiểm chứng riêng.** Chạy lại code tác giả trong môi trường Keras 3 phát hiện lỗi ghép cột (§3.1 mục 8), nên không thể dùng nó làm chuẩn để tách ảnh hưởng thư viện | Chưa xác định | §3.8 |
| 8 | **Phần cứng** | — | Toàn bộ chạy trên CPU, không có ràng buộc bộ nhớ hay thời gian ảnh hưởng đến cấu hình (≈2–139 giây mỗi lần chạy) | Không | — |

**Phần chưa giải thích được** (nêu rõ trong slide):
- ISOLET còn khoảng 1 điểm thấp hơn paper sau khi đã khớp dữ liệu và kiến trúc. Code tác giả chạy nguyên văn cho 92.6% (8 lần), xa paper hơn nhóm, nên không thu hẹp được khoảng này.
- SP DDCL-Density/Point cao hơn Self-Paced trong paper ở Haberman nhưng không trong nhóm. SMOTE của tác giả gần như không tạo mẫu nào ở tập này nên cơ chế SMOTE không giải thích được.

---

## 3. So sánh với code gốc (yêu cầu 5.3)

Code tác giả (`ECOLS-research-group/DDCL`, commit `c72c344`) chỉ được **đọc, chạy và đối chiếu đầu ra**; nhóm không sao chép vào `src/`. Hai lưu ý để minh bạch:
- [`tools/experiment/run_author_code.py`](../tools/experiment/run_author_code.py) chạy nguyên văn code tác giả (30 lần × 8 tập × 6 chiến lược trong `outputs/author_rerun/`), chỉ đặt seed và ghi thêm lịch sử huấn luyện.
- [`tools/experiment/author_ablation.py`](../tools/experiment/author_ablation.py) sao lại từng dòng một hàm của tác giả để giữ được các dòng test đã lấy mẫu, chỉ phục vụ chẩn đoán. Nó nằm ngoài `src/` và không phải sản phẩm triển khai của nhóm.

### 3.1 Chỗ hai pipeline rẽ khác nhau

| # | Bước | Code tác giả | Bản của nhóm | Bằng chứng | Hệ quả cho R1 |
|---|---|---|---|---|---|
| 1 | Thứ tự dữ liệu của No Curriculum và Self-Paced | `groupby(class)` rồi nối, **xếp liền theo lớp, không xáo** | Hoán vị ngẫu nhiên cố định theo seed | Độ thuần lớp trong batch của tác giả 0.90–0.99 (xáo i.i.d.: 0.58–0.74); loss train cuối của No Curriculum cao nhất (Haberman 0.320 so với 0.198–0.267 ở các nhánh khác) | Baseline No Curriculum của tác giả bất lợi; nhóm không chịu bất lợi này, nên "curriculum tốt hơn No Curriculum" yếu hơn ở nhóm |
| 2 | Mẫu cuối mỗi epoch | `batch(32, drop_remainder=True)`: **bỏ `n_train mod 32` mẫu cuối**, luôn là lớp có nhãn lớn nhất | `drop_last=False`, dùng hết | New-Thyroid chạy 30 lần bằng code tác giả: recall lớp 2 = **0.000** ở mọi lần, accuracy 85.29 so với paper 93.14 | Ở New-Thyroid, đây là lý do lần chạy lại code tác giả thấp xa paper; nhóm dùng hết mẫu |
| 3 | Callback SPL | Sửa list và DataFrame riêng của callback, nhưng `model.fit` đã tạo bộ nạp dữ liệu từ đầu: **số batch mỗi epoch không đổi** (7 ở Haberman, 5 ở New-Thyroid, suốt 40 epoch kiểm) | Lọc batch thật theo loss và λ, có replay | Đếm batch/epoch của code tác giả; `fit` dùng `shuffle=True` mặc định | SPL của tác giả thực chất là huấn luyện xáo thường; SPL của nhóm có lọc nên tốn ≈1.7–2× bước (Optical, §2 nguyên nhân 4) |
| 4 | Ngưỡng λ | `if λ < 0.6: λ *= 1.1`: vượt tối đa (→ 0.644); ngưỡng chỉ bật từ epoch 10 | `min(0.6, λ·1.1)` sau mỗi epoch, bật từ epoch 1 | Log λ của callback | Không còn quan trọng với tác giả vì callback không có hiệu lực |
| 5 | SMOTE | Chạy **trước khi chia train/val/test** trên toàn bộ dữ liệu | Không dùng (A04) | Pima: +1.48 điểm khi bật, và **toàn bộ phần tăng đến từ mẫu tổng hợp nằm trong test** (mẫu thật 70.37 so với 70.44 không SMOTE; mẫu tổng hợp đoán đúng 92.8%) | Có thể làm SP DDCL-Density/Point của paper ở Pima cao hơn nhóm |
| 6 | Chia dữ liệu | `sample(frac=0.2)` rồi `sample(frac=0.1)` của phần còn lại (test ≈ 8%), không phân tầng, không seed | Stratified 70/20/10, lưu `row_id`, seed 0–29 | Số mẫu test của tác giả 17–110 | Xem §2 nguyên nhân 1 |
| 7 | Kiến trúc | Tinh chỉnh bằng Bayesian optimisation theo từng tập | (64, 32) cố định (A12) | Haberman với kiến trúc tác giả: 64.8–67.3% | Xem §2 nguyên nhân 2 |
| 8 | Môi trường Keras 3.4.1 | Nhánh SPL đưa cột dạng list theo vị trí khi huấn luyện nhưng dạng dict theo tên khi dự đoán; Keras ghép list theo **thứ tự chữ cái** | PyTorch, không có vấn đề này | Banknote, Clean1, Breast Cancer: đầu ra lệch tới 0.28–0.41; chạy lại SPL chỉ đạt 53–63% (paper 92–99%) | Các ô chạy lại SPL ở ba tập này không dùng được để đối chiếu; không ảnh hưởng đến bản của nhóm |

### 3.2 Chỗ nhóm đã sửa trong bản dựng lại

- NoCL xáo ngẫu nhiên thay cho xếp theo lớp (mục 1), dùng hết mẫu (mục 2).
- SPL lọc batch thật (mục 3) và λ cập nhật chặn trên đúng (mục 4).
- Không SMOTE trước khi chia (mục 5), chia phân tầng có seed và lưu `row_id` (mục 6).
- Loader kiểm checksum, split không giao nhau, test đánh giá đúng một lần.

### 3.3 Hệ quả cho cách đọc R1

Khi nhóm không tái lập được một con số của paper, có hai khả năng khác nhau: bản dựng lại lệch, hoặc **chính quy trình tạo số liệu của paper có những đặc điểm trên** (mục 1–5). Chỉ đối chiếu số thì không phân biệt được hai khả năng; đối chiếu với code gốc phân biệt được. Hai quan sát gợi ý số liệu paper không đến nguyên vẹn từ code đã công bố: No Curriculum New-Thyroid chạy từ code công bố là 85%, paper là 93.14%; và SPL ở Banknote chạy lại trong Keras 3 (đúng phiên bản README) chỉ đạt 61–63%, paper 99.9%.

---

## 4. Tóm tắt cho slide

1. R1 đạt độ lệch trung vị 0.70% so với paper trên 60 ô; 14 ô đáng xem xét theo p thô, trong đó 7 ô vững sau hiệu chỉnh Holm, tập trung ở ISOLET (6 ô) và Optical SP DDCL-Density.
2. Haberman cao hơn paper 2.5–5.5 điểm ở mọi chiến lược: do kiến trúc tác giả lớn và khớp nhiễu; đã kiểm chứng bằng cách chạy pipeline nhóm với kiến trúc đó.
3. Thứ tự giữa 6 chiến lược không khẳng định được ở cả paper lẫn nhóm: khoảng chênh trong paper không vượt mức nhiễu ở cả 10 tập; ở nhóm chỉ Optical có khác biệt, theo hướng SPL thấp hơn do thêm bước tối ưu.
4. Đối chiếu code gốc tìm thấy 5 điểm rẽ nhánh có tác động đo được (thứ tự theo lớp, bỏ mẫu cuối, callback SPL không có hiệu lực, SMOTE trước khi chia, lỗi ghép cột ở Keras 3), phần lớn làm bất lợi baseline No Curriculum của tác giả.
5. Còn mở: ISOLET lệch khoảng 1 điểm, và ảnh hưởng riêng của thư viện (TensorFlow so với PyTorch) chưa tách được.

## 5. Việc còn thiếu theo checklist

- [ ] Đồng bộ run lên W&B công khai và điền bảng ánh xạ thí nghiệm → script → link W&B → một dòng mô tả vào README (hiện README chưa có).
- [ ] Mỗi số trong slide trích run W&B (hiện chỉ trích được theo tên thư mục run).
- [ ] Xác nhận người phụ trách 7 tập còn lại; phần Table 3 (R2) xem doc 13 §4–5.

Số liệu trong bảng §1 được sinh bằng [`tools/analysis/paper_vs_group_table.py`](../tools/analysis/paper_vs_group_table.py) từ `r1_summary.csv`.
