# Vì sao kết quả Table 1, 2 của nhóm khác paper: giả thuyết, lý thuyết và thực nghiệm kiểm chứng

Tài liệu nối tiếp [13_CODE_VS_PAPER.md](13_CODE_VS_PAPER.md) và [17_TRAINING_LOOP_VS_PAPER.md](17_TRAINING_LOOP_VS_PAPER.md). Mục tiêu: giải thích (1) vì sao độ chính xác của nhóm cao hơn hoặc thấp hơn paper ở từng tập dữ liệu, (2) vì sao thứ tự hiệu quả giữa 6 chiến lược không giống paper. Mỗi giả thuyết có **lý do lý thuyết** và **bằng chứng thực nghiệm**; giả thuyết nào bị bác bỏ hay chưa giải thích hết cũng được ghi lại.

Ngày lập: 2026-11-20.

---

## 0. Kết luận ngắn

| # | Giả thuyết | Kết luận | Ảnh hưởng chính |
|---|---|---|---|
| H1 | Nhiễu đánh giá: test ≈ 8%, không phân tầng, split ngẫu nhiên không seed | **Ủng hộ mạnh** | Toàn bộ thứ tự chiến lược trong paper; phần lớn chênh lệch ở 6 tập nhỏ |
| H2 | Table 1 ghép hai đợt thí nghiệm khác nhau | **Xác nhận** (văn bản + số liệu) | So sánh NoCL/Density/Point với 3 dòng SPL |
| H3 | Kiến trúc: tác giả tinh chỉnh theo từng tập, nhóm cố định (64, 32) | **Ủng hộ mạnh** ở Haberman; một phần ở ISOLET | Haberman nhóm cao hơn paper 2.5–5.5 điểm |
| H4 | Phiên bản dữ liệu ISOLET (7797 so với 6238 dòng) | **Ủng hộ**, bù trừ với H3 | ISOLET |
| H5 | Baseline No Curriculum của tác giả bất lợi (dữ liệu xếp theo lớp, không xáo, `drop_remainder`) | **Ủng hộ** (cơ chế đo được + dấu hiệu hệ thống 9/10 tập) | NoCL của paper thấp tương đối; "curriculum tốt hơn NoCL" |
| H6 | SPL trong code tác giả không lọc batch nào; SPL của nhóm lọc thật và tốn ≈1.7–2× bước | **Xác nhận** cơ chế; giải thích Optical | Thứ tự SPL so với non-SPL; Optical, ISOLET |
| H7 | SMOTE chạy trước khi chia train/val/test (code tác giả) | **Ủng hộ một phần**: chỉ có tác động đo được ở Pima (+1.5 điểm), Cancer | SP-D/SP-P cao hơn SP trong paper |
| H8 | Môi trường chạy lại (Keras 3) làm hỏng nhánh SPL khi cột không theo thứ tự chữ cái | **Xác nhận**, nhưng chỉ ảnh hưởng **lần chạy lại code tác giả**, không ảnh hưởng paper | Loại các ô chạy lại không hợp lệ |

Hai ý quan trọng nhất:

1. **Sau hiệu chỉnh Holm cho 60 phép so sánh, chỉ ISOLET (cả 6 chiến lược) và Optical SP-Density khác paper có ý nghĩa thống kê.** Phần còn lại nằm trong mức nhiễu của giao thức đánh giá.
2. **Thứ tự 6 chiến lược trong paper không phân biệt được với trường hợp "6 chiến lược như nhau"** ở cả 10 tập (§3.1), và không tái lập được ngay cả khi chạy lại bằng code tác giả. Phần có tính hệ thống trong thứ tự đó đến từ chi tiết cài đặt (H5, H6, H7), không đến từ thứ tự dễ → khó.

---

## 1. Dữ liệu và phương pháp

**Ba nguồn số liệu**

| Nguồn | Ở đâu | Ghi chú |
|---|---|---|
| Paper | `dynamic-ddcl.pdf` Table 1 (trang 8), Table 2 (trang 9) | σ trong paper là độ lệch chuẩn tổng thể (`ddof=0`, `curriculum_lib.py:204`) |
| Nhóm | `outputs/single_model/` (= [`outputs/r1_summary.csv`](../outputs/r1_summary.csv)), 30 seed × 10 tập × 6 chiến lược | Stratified 70/20/10, MLP (64, 32) |
| Code tác giả chạy lại | `outputs/author_rerun/` (`tools/run_author_code.py`), 30 lần × 8 tập × 6 chiến lược | Nguyên văn code ECOLS, TF 2.17 / Keras 3.4.1 |

**Thí nghiệm bổ sung trong tài liệu này** (đều ghi ra ngoài các thư mục kết quả chính thức):

| Mã | Câu hỏi | Script | Kết quả thô |
|---|---|---|---|
| E1 | Callback SPL của tác giả có đổi dữ liệu `model.fit` thấy không? | [`tools/gap_analysis/tf_checks.py`](../tools/gap_analysis/tf_checks.py) | log trong mục §3.6 |
| E2 | Keras 3 ghép input dạng list với tên cột thế nào? | như trên | §3.8 |
| E5 | SMOTE bật/tắt, mọi thứ khác giữ nguyên, trên code tác giả | [`tools/gap_analysis/author_ablation.py`](../tools/gap_analysis/author_ablation.py) | [`outputs/gap_analysis/author_ablation_runs.csv`](../outputs/gap_analysis/author_ablation_runs.csv) |
| E6 | No Curriculum của tác giả: lớp nào bị bỏ ở đuôi mỗi epoch? | như trên | như trên |
| E7 | ISOLET: tách tác động kiến trúc và phiên bản dữ liệu | [`tools/gap_analysis/group_ablation.py`](../tools/gap_analysis/group_ablation.py) | [`outputs/gap_analysis/group_ablation_runs/`](../outputs/gap_analysis/group_ablation_runs/) |
| E8 | Optical: SPL của nhóm thấp hơn vì curriculum hay vì thêm bước tối ưu? | như trên | như trên |
| — | Độ thuần lớp trong batch của các thứ tự dữ liệu tác giả | [`tools/gap_analysis/batch_purity.py`](../tools/gap_analysis/batch_purity.py) | §3.5 |
| — | Kiểm định, hạng, thống kê tổng hợp | [`stats.py`](../tools/gap_analysis/stats.py), [`analyze_ablations.py`](../tools/gap_analysis/analyze_ablations.py) | [`welch.csv`](../outputs/gap_analysis/welch.csv), [`three_way.csv`](../outputs/gap_analysis/three_way.csv) |

**Kiểm định**: nhóm so với paper dùng Welch t-test từ (trung bình, σ, n = 30), hiệu chỉnh Holm trên 60 ô. Các thí nghiệm ghép cặp theo seed dùng Wilcoxon và khoảng tin cậy bootstrap 95%. Quy luật qua nhiều tập dùng Wilcoxon trên 10 tập.

---

## 2. Bức tranh chênh lệch

Δ = nhóm − paper (điểm %). In đậm: p < 0.05 trước hiệu chỉnh; † : còn ý nghĩa sau Holm.

| Tập | NoCL | Density | Point | Self-Paced | SP-Density | SP-Point |
|---|---|---|---|---|---|---|
| Breast Cancer (D) | +0.20 | −0.10 | −0.77 | +0.25 | −0.31 | −0.83 |
| Cancer | +1.43 | −0.47 | −0.19 | +0.64 | −0.11 | −0.58 |
| Haberman | **+5.46** | +3.30 | **+4.93** | **+4.71** | +2.48 | +3.12 |
| Liver | −0.95 | −0.11 | −1.23 | −0.96 | −1.05 | −2.90 |
| Pima | −0.07 | −0.22 | +0.36 | +0.28 | −1.41 | −1.27 |
| New-Thyroid | +2.47 | −0.19 | +1.03 | +0.86 | −0.47 | +2.04 |
| ISOLET | **−0.89 †** | **−0.96 †** | **−0.92 †** | **−0.70 †** | **−0.71 †** | **−0.72 †** |
| Optical Digits | −0.02 | −0.12 | −0.17 | **−0.42** | **−0.74 †** | **−0.44** |
| Clean1 | +1.39 | +0.53 | +0.60 | +0.11 | +0.90 | −0.79 |
| Banknote | **+0.12** | +0.09 | +0.06 | +0.06 | **+0.12** | +0.12 |

Ba nhóm hiện tượng cần giải thích:

- **Haberman cao hơn paper ở cả 6 chiến lược** (+2.5 đến +5.5). Từng ô riêng không qua Holm, nhưng việc cả 6 ô cùng dấu là có tính hệ thống (§3.3).
- **ISOLET thấp hơn đều khoảng 0.7–1.0 điểm**, có ý nghĩa (§3.4).
- **Optical: chỉ 3 chiến lược SPL thấp hơn** (§3.6).

Ngoài ra có hai quy luật nhỏ nhưng nhất quán qua các tập (mỗi quy luật p ≈ 0.006): No Curriculum của paper thấp **tương đối** so với các chiến lược khác (§3.5), và SP-D/SP-P của paper cao tương đối so với Self-Paced (§3.7).

---

## 3. Các giả thuyết

### 3.1 H1: Nhiễu của giao thức đánh giá

**Lý thuyết.** Code tác giả chia dữ liệu như sau (`curriculum_lib.py:238-245`): `validation = sample(20%)`, rồi `test = sample(10%)` **của phần còn lại**, tức test ≈ 8% tổng; không phân tầng, không đặt seed. Với n_test mẫu và độ chính xác thật p, độ lệch chuẩn của accuracy một lần chạy chỉ do lấy mẫu test là √(p(1−p)/n_test). Độ lệch chuẩn của trung bình 30 lần là SD/√30. Nếu 6 chiến lược thật ra như nhau, khoảng chênh (max − min) của 6 trung bình có kỳ vọng ≈ 2.53 × SE.

**Thực nghiệm 1: σ của paper đúng bằng σ nhị thức của tập test 8%.**

| Tập | n_test (tác giả) | σ nhị thức | σ trung bình trong paper | σ nhóm |
|---|---|---|---|---|
| Haberman | 24 | 9.57 | 9.71 | 6.46 |
| New-Thyroid | 17 | 5.49 | 5.39 | 4.31 |
| Liver | 28 | 8.74 | 7.92 | 7.10 |
| Pima | 61 | 5.75 | 5.94 | 5.53 |
| Cancer | 37 | 3.17 | 3.18 | 2.18 |
| Breast Cancer (D) | 46 | 2.61 | 2.60 | 2.16 |
| Clean1 | 38 | 4.31 | 4.35 | 4.00 |
| Banknote | 110 | 0.29 | 0.28 | 0.00 |
| Optical | 306 | 0.75 | 0.74 | 0.71 |
| ISOLET | 499 | 0.86 | 0.66 | 0.69 |

Gần như toàn bộ phương sai trong paper là phương sai lấy mẫu tập test. Phương sai do huấn luyện gần như không đáng kể so với nó.

**Phần nào do "không phân tầng", phần nào do "test nhỏ".** Với recall từng lớp r_c và tỷ lệ lớp π_c, phương sai khi lấy test ngẫu nhiên không phân tầng là p(1−p)/n. Khi phân tầng, phương sai giảm đúng một lượng Σ π_c (r_c − p)² / n, tức phần do tỷ lệ lớp trong test dao động. Lượng này chỉ lớn khi recall giữa các lớp chênh nhau nhiều. Hai cách chia cho **cùng kỳ vọng accuracy**; khác nhau chỉ ở phương sai, nên việc không phân tầng không tạo lệch trung bình và không ưu ái chiến lược nào. Tính với recall thực tế của nhóm và n_test của tác giả:

| Tập | n_test | SD không phân tầng | SD phân tầng | % phương sai do không phân tầng | P(test thiếu hẳn một lớp) |
|---|---|---|---|---|---|
| Haberman | 24 | 9.26 | 7.69 | **31%** | 0.1% |
| New-Thyroid | 17 | 4.96 | 4.89 | 3% | **12.6%** |
| Liver | 28 | 8.82 | 8.67 | 3% | 0% |
| Pima | 61 | 5.77 | 5.61 | 5% | 0% |
| Cancer, BCD, Clean1, Optical, ISOLET | 37–499 | | | 0–3% | 0% |

Yếu tố chính là **tập test nhỏ** (≈ 8%). Không phân tầng chỉ đáng kể ở Haberman, nơi lớp lệch và recall lớp thiểu số (≈ 29%) khác xa lớp đa số (≈ 86%). Đây là thuộc tính của giao thức đánh giá, không liên quan đến cách mô hình học trên dữ liệu. σ của nhóm nhỏ hơn vì test 10% và phân tầng. Đây cũng là lý do Table 1 có các giá trị kiểu 45.833 = 11/24, 82.353 = 14/17 (đã ghi ở [13_CODE_VS_PAPER.md](13_CODE_VS_PAPER.md) §5).

**Thực nghiệm 2: khoảng chênh giữa 6 chiến lược trong paper so với trường hợp "không có khác biệt thật"** (mô phỏng 200 000 lần với SE của chính paper):

| Tập | Khoảng chênh trong paper | Kỳ vọng nếu không có khác biệt | P(≥ quan sát) | Chiến lược "tốt nhất" trong paper |
|---|---|---|---|---|
| Breast Cancer (D) | 1.09 | 1.21 | 0.59 | DDCL-Point |
| Cancer | 1.90 | 1.49 | 0.20 | DDCL-Density |
| Haberman | 4.31 | 4.50 | 0.52 | DDCL-Density |
| Liver | 1.67 | 3.71 | 0.97 | SP DDCL-Point |
| Pima | 1.80 | 2.76 | 0.85 | DDCL-Density |
| New-Thyroid | 2.94 | 2.51 | 0.29 | SP DDCL-Density |
| ISOLET | 0.37 | 0.31 | 0.28 | DDCL-Density |
| Optical | 0.19 | 0.34 | 0.93 | SP DDCL-Density |
| Clean1 | 2.53 | 2.05 | 0.23 | SP DDCL-Point |
| Banknote | 0.06 | 0.13 | 0.96 | DDCL-Point |

Không tập nào có khoảng chênh lớn bất thường. Các chữ đậm "tốt nhất" trong Table 1, 2 tương thích với việc chọn cực đại của 6 số nhiễu.

**Thực nghiệm 3: chạy lại chính code tác giả không tái lập thứ tự của paper.** Hệ số Spearman giữa thứ hạng 6 chiến lược trong paper và trong lần chạy lại bằng code tác giả, trên 4 tập có lần chạy lại hợp lệ (§3.8): Cancer −0.09, Haberman +0.03, Liver −0.23, Pima +0.49 (trung bình ≈ 0.05). Giữa paper và nhóm cũng quanh 0 (từ −0.43 đến +0.71). Cùng một code mà đổi seed đã đủ đảo thứ tự.

**Kết luận H1.** Ủng hộ mạnh. Hệ quả cho nhóm: không nên đọc "chiến lược A tốt hơn B" từ Table 1, 2 khi chênh lệch dưới khoảng 2 × √2 × SE (Haberman ≈ 5 điểm, New-Thyroid ≈ 2.8, Pima ≈ 3, Cancer ≈ 1.6, ISOLET/Optical ≈ 0.4).

### 3.2 H2: Table 1 ghép hai đợt thí nghiệm

**Lý do.** Chú thích Table 1 viết: "The shaded rows represent results from [16]" ([16] là bài Static DDCL, IEEE Access 2024).

**Bằng chứng.** Các dòng No Curriculum, DDCL-Density, DDCL-Point của Table 1 **trùng từng chữ số** với Table 2 (Neural Network) của `static-ddcl.pdf` trang 5. Ví dụ: Haberman 65.833 ± 8.898 / 69.167 ± 10.353 / 67.222 ± 9.424; New-Thyroid 93.137 ± 5.280 / 95.490 ± 5.409 / 94.118 ± 5.683. Chỉ ba dòng SPL được chạy mới cho bài Dynamic. Table 2 của bài Dynamic (4 tập mới) không có chú thích này nên cả 6 dòng là cùng một đợt.

**Hệ quả.** Ở 6 tập của Table 1, so sánh "SPL so với curriculum tĩnh" là so giữa hai đợt chạy, với hai phiên bản code/môi trường có thể khác nhau (xem thêm §3.5 và §3.8, có dấu hiệu code công bố không phải code sinh ra các số này). Lúc này nhiễu H1 cộng thêm khác biệt giữa hai đợt.

### 3.3 H3: Kiến trúc mạng

**Lý thuyết.** Tác giả dùng mạng tinh chỉnh bằng Bayesian optimisation cho từng tập (`curriculum_lib.py:27-43`). Ví dụ Haberman 352-512-16-16-16 (ReLU/tanh, dropout 0.1), ISOLET một lớp 512 ReLU, Optical 512-192-160-480-80 (dropout 0.3). Nhóm dùng (64, 32) cố định, không dropout (A12). Haberman chỉ có 3 đặc trưng và khả năng tách lớp thấp: lớp đa số chiếm 73.5%, các phương pháp khác trong chính bài Static chỉ đạt 68–74%. Trên bài toán như vậy, mạng dung lượng lớn sẽ khớp nhiễu nhãn của khoảng 220 mẫu train, kéo dự đoán khỏi lớp đa số và làm accuracy thấp hơn baseline.

**Bằng chứng (pipeline nhóm, chỉ đổi kiến trúc; `outputs/runs_final_class_blocks_author_arch/`):**

| Haberman, 180 lần chạy (6 chiến lược × 30) | Loss train cuối | Accuracy | Recall lớp đa số | Recall lớp thiểu số |
|---|---|---|---|---|
| Nhóm, (64, 32) | 0.334 | 71.36 | 86.2 | 28.8 |
| Nhóm, kiến trúc tác giả | **0.150** | **66.38** | 78.4 | 31.9 |
| Paper (trung bình 6 dòng) | — | 67.36 | — | — |
| Nhóm, (64, 32), dừng sớm theo val-loss (epoch ≈ 50) | — | 74.25 | — | — |

Với kiến trúc tác giả, 6 chiến lược của nhóm cho 64.8–67.3%, nằm gọn trong dải của paper (64.9–69.2%). Loss train giảm còn một nửa trong khi accuracy test giảm khoảng 5 điểm, đúng dấu hiệu khớp nhiễu. Dừng sớm đưa accuracy về khoảng baseline đa số.

Ở các tập khác, tác động của kiến trúc nhỏ hoặc ngược chiều. Pima với kiến trúc tác giả: 69.4–71.1 (mặc định 70.2–73.5, paper 70.9–72.7). Clean1: 86.3–92.6 (paper 91.3–93.8). Banknote (5 seed): 100% như mặc định. ISOLET và Optical xem §3.4, §3.6.

**Kết luận H3.** Đây là nguyên nhân chính khiến Haberman của nhóm cao hơn paper. Lưu ý: kiến trúc tác giả làm cả 6 chiến lược giảm như nhau nên không đổi thứ tự.

### 3.4 H4 + H3 ở ISOLET: phiên bản dữ liệu và kiến trúc

**Lý do.** File `ISOLET.csv` của tác giả là 6238 dòng, **trùng từng dòng với isolet1–4** (6238 dòng đầu trong bản phát hành của nhóm; đã kiểm bằng khoảng cách láng giềng gần nhất = 0). Nhóm dùng đủ 7797 dòng (thêm isolet5). Thêm dữ liệu thường tăng accuracy; mạng một lớp 512 có dung lượng lớn hơn hẳn (64, 32) với 617 đặc trưng và 26 lớp.

**Thực nghiệm E7** (No Curriculum, seed 0–9, ghép cặp với run chính thức):

| Cấu hình | Accuracy |
|---|---|
| Nhóm chính thức: 7797 dòng, (64, 32) | 95.23 |
| 6238 dòng, (64, 32) | 94.12 (Δ −1.11, p = 0.049) |
| 7797 dòng, kiến trúc tác giả | 95.44 (Δ +0.21, n.s.) |
| **6238 dòng, kiến trúc tác giả** (sát cấu hình tác giả nhất) | **95.13** |
| Paper, No Curriculum | 96.23 |

Hai yếu tố có tác động thật nhưng **bù trừ nhau**: dữ liệu ít hơn làm giảm khoảng 1.1 điểm, còn kiến trúc tác giả tăng 1.0 điểm khi dữ liệu ít (p = 0.01). Với cấu hình sát tác giả nhất, nhóm vẫn thấp hơn paper khoảng 1.1 điểm, gấp khoảng 7 lần SE của paper.

**Đối chứng bằng chính code tác giả** (No Curriculum, 8 lần, file 6238 dòng, kiến trúc 512 ReLU, khoảng 17 phút mỗi lần): **92.59 ± 1.51** (89.8–94.4), n_test = 499. Kết quả này thấp hơn paper (96.23 ± 0.46) khoảng 3.6 điểm và thấp hơn cả nhóm. Mức này trùng với NoCL xếp theo khối lớp trong pipeline nhóm (`runs_final_class_blocks`: 92.97 ± 5.87), tức là với 26 lớp, dữ liệu xếp liền theo lớp không xáo làm giảm accuracy thật sự (§3.5).

**Kết luận H3/H4 ở ISOLET.** Kiến trúc và phiên bản dữ liệu có tác động thật nhưng bù trừ nhau, nên không giải thích được chênh lệch còn lại. Code công bố của tác giả cho kết quả **xa paper hơn** kết quả của nhóm. Phần chênh còn lại khoảng 1 điểm vì vậy không tái lập được bằng code công bố. Điều này phù hợp với suy luận ở §3.8 rằng số liệu paper được sinh từ một phiên bản code hoặc môi trường khác.

### 3.5 H5: Baseline No Curriculum của tác giả bị bất lợi

**Lý thuyết.** Trong code tác giả, No Curriculum và Self-Paced lấy dữ liệu bằng `pd.concat(experiment_dataset.all_data)`. `all_data` được tạo bằng `groupby(class)` (`dataset.py:37-40`), nên **dữ liệu luôn xếp liền theo lớp**: toàn bộ lớp 0 trước, rồi lớp 1. Nhánh không SPL đưa vào `model.fit` một `tf.data.Dataset` **không xáo** và `batch(32, drop_remainder=True)` (`curriculum_lib.py:258`). Hệ quả có thể dự đoán:

1. Batch gần như chỉ có một lớp, nên gradient lệch theo lớp đang học. Mô hình dao động giữa các khối lớp và hội tụ chậm hơn.
2. Mỗi epoch luôn bỏ **cùng** `n_train mod 32` mẫu cuối, tức các mẫu cuối của lớp có nhãn lớn nhất. Các mẫu này không bao giờ được học.

Thứ tự Density/Point của tác giả gộp lớp theo từng quantile, nên batch trộn lớp hơn. Vì vậy, so "curriculum với NoCL" trong code này đồng thời là so "batch trộn lớp với batch một lớp". NoCL của nhóm là một hoán vị ngẫu nhiên nên không chịu bất lợi này.

**Bằng chứng 1: độ thuần lớp của batch** (tỷ lệ lớp chiếm nhiều nhất trong batch; 1.0 = batch một lớp; trung bình 10 lần chia):

| Tập | NoCL tác giả | Density tác giả | Point tác giả | Xáo i.i.d. |
|---|---|---|---|---|
| Haberman | 0.973 | 0.887 | 0.752 | 0.737 |
| Pima | 0.989 | 0.794 | 0.787 | 0.652 |
| Liver | 0.968 | 0.731 | 0.722 | 0.603 |
| New-Thyroid | 0.902 | 0.682 | 0.814 | 0.695 |
| Cancer | 0.986 | 0.786 | 0.741 | 0.629 |
| Clean1 | 0.984 | 0.774 | 0.695 | 0.587 |
| Banknote | 0.994 | 0.861 | 0.848 | 0.583 |

**Bằng chứng 2: loss huấn luyện cuối theo đúng thứ tự độ thuần.** Trong lần chạy lại code tác giả: Haberman NoCL 0.320 > Density 0.267 > Point 0.259 > các nhánh SPL (xáo i.i.d., §3.6) 0.20–0.21; Pima 0.176 > 0.142 > 0.125 > 0.067–0.074. Hình 5 của bài Static cũng cho thấy đường loss của No Curriculum nằm trên hai đường DDCL ở Haberman, Liver, Pima, New-Thyroid. Bài Static diễn giải hình này là "DDCL hội tụ nhanh hơn"; cơ chế ở đây giải thích được cùng hiện tượng mà không cần đến thứ tự dễ → khó.

**Bằng chứng 3 (E6): mẫu bị bỏ ở đuôi.** Số mẫu bỏ mỗi epoch = n_train mod 32: Haberman 29, New-Thyroid 27, Liver 24, BCD 25, Clean1 23, Banknote 28, Pima 9, Cancer 9. Với New-Thyroid, lớp 2 chỉ có khoảng 22 mẫu train nên **toàn bộ lớp 2 không bao giờ được học**. Chạy 30 lần bằng code tác giả: accuracy 85.29 ± 7.40, **recall lớp 2 = 0.000 ở cả 30 lần**, 636/810 mẫu bị bỏ là lớp 2. Lần chạy lại trước đó của nhóm (84.90%) có cùng nguyên nhân.

**Bằng chứng 4: dấu hiệu trong số liệu paper.** Lấy (Δ nhóm − paper ở NoCL) trừ (Δ trung bình của 5 chiến lược còn lại) cho từng tập. Phép trừ này loại các dịch chuyển chung theo tập như kiến trúc. Kết quả dương ở **9/10 tập**, trung bình +0.78 điểm, Wilcoxon p = 0.006. No Curriculum của paper thấp có hệ thống so với các chiến lược khác, đúng như cơ chế dự đoán.

**Giới hạn.** NoCL New-Thyroid của paper là 93.14%, không phải ≈ 85%, nên đợt Static (nguồn của dòng này) không bị bỏ trọn lớp 2. Cơ chế 2 vì vậy không áp dụng nguyên vẹn cho paper. Cơ chế 1 (batch một lớp) phù hợp với Hình 5 của bài Static nhưng không kiểm chứng trực tiếp được trên code của đợt đó. Trong pipeline nhóm, xếp theo khối lớp mà không bỏ đuôi (`runs_final_class_blocks`) **không** làm accuracy giảm rõ (Haberman 73.1 so với 71.3, Pima 73.5 so với 71.7), trừ ISOLET (92.97 ± 5.87 so với 95.34). Ngoại lệ ISOLET được xác nhận bằng code tác giả: NoCL chạy nguyên văn đạt 92.59 ± 1.51, gần bằng 92.97 của pipeline nhóm khi xếp theo khối lớp (§3.4). Vậy tác động của cơ chế 1 lên accuracy phụ thuộc vào số lớp: rõ khi có nhiều lớp (26 khối), nhỏ hoặc không thấy ở các tập nhị phân. Tác động lên loss huấn luyện thì thấy ở mọi tập.

### 3.6 H6: SPL của tác giả thực chất không lọc batch; SPL của nhóm tốn thêm bước

**Lý thuyết.** Nhánh SPL của tác giả gọi `model.fit(x_list, y, batch_size=32, epochs=200, callbacks=[Custom_Callback])` với mảng NumPy (`curriculum_lib.py:123`). Keras tạo bộ nạp dữ liệu **một lần** khi `fit` bắt đầu. Callback chỉ sửa một list Python và một DataFrame riêng của nó (`custom_callback.py:110-113`), nên các thay đổi này không thể đến được bộ nạp đang chạy. `fit` với mảng NumPy mặc định `shuffle=True`, nên mỗi epoch dữ liệu được xáo lại.

**Thực nghiệm E1** (code tác giả, đếm số batch thực sự huấn luyện mỗi epoch, 40 epoch):

```
Haberman SP-Density  (221 mẫu train):
  batches/epoch : 7 7 7 ... 7          (mọi epoch đều 7 = ceil(221/32))
  callback subset flag: False ×17, rồi True/False xen kẽ
  số dòng trong DataFrame của callback: 221 ... 32 32 32 ... 128 ... 221
  fit kwargs: batch_size=32, epochs=200; shuffle: dùng mặc định (True)
New-Thyroid SP-Density (155 mẫu train): batches/epoch = 5 ở mọi epoch, dù callback có lúc chỉ giữ 64 dòng
```

Callback có tính tập "dễ", nhưng mô hình vẫn huấn luyện trên **toàn bộ dữ liệu, xáo mỗi epoch**. Ngưỡng chỉ bật từ epoch 10, và λ vượt mức tối đa (0.644 > 0.6) vì phép so sánh đặt trước phép nhân (`custom_callback.py:80-81`). Hai chi tiết này không còn quan trọng vì callback không có hiệu lực.

**Hệ quả với code tác giả:**

- Self-Paced ≡ huấn luyện thường, xáo mỗi epoch, không bỏ đuôi.
- SP-Density ≡ SP-Point ≡ Self-Paced cộng với các mẫu SMOTE (thứ tự curriculum bị xáo mất). Chúng chỉ khác Self-Paced ở SMOTE (§3.7).
- Ba nhánh SPL **không bỏ đuôi và không xếp theo lớp**, nên tránh được cả hai bất lợi ở §3.5. Điều này giải thích vì sao loss của SPL thấp nhất trong code tác giả.

Ngược lại, SPL của nhóm lọc batch thật và replay (doc 17), tốn khoảng 1.7–2.0× số bước tối ưu so với huấn luyện thường.

**Thực nghiệm E8: Optical, nơi SPL của nhóm thấp hơn paper có ý nghĩa.** Seed 0–9, ghép cặp:

| So sánh | Δ (điểm) | KTC 95% | p |
|---|---|---|---|
| SP-Density − NoCL (200 epoch, chính thức) | −0.70 | [−1.20, −0.29] | 0.004 |
| NoCL 370 epoch − NoCL 200 epoch (+85% bước, bằng ngân sách SPL) | −0.65 | [−0.97, −0.37] | 0.004 |
| **SP-Density − NoCL khi cùng số bước** | **−0.05** | [−0.73, +0.57] | 0.91 |
| Kiến trúc tác giả (dropout 0.3): SP-Density − NoCL | −0.13 | [−0.47, +0.23] | 0.45 |

SPL của nhóm thấp hơn trên Optical **hoàn toàn vì số bước tối ưu tăng**: mạng không có regularisation bị overfit thêm. Khi cân số bước, SPL ngang NoCL. Paper không thấy hiện tượng này vì SPL của tác giả không thêm bước nào, và mạng Optical của tác giả có dropout 0.3.

**Kết luận H6.** Xác nhận. Đây là nguyên nhân chính khiến thứ tự "SPL so với non-SPL" của nhóm khác paper. Ở các tập lớn (Optical, ISOLET) nhóm thấy SPL thấp hơn một chút; trong paper, SPL tương đương hoặc cao hơn.

### 3.7 H7: SMOTE trước khi chia train/validation/test

**Lý thuyết.** `distribution.py:36` bật SMOTE cho Density, Point, SP-Density, SP-Point. SMOTE được áp lên **toàn bộ dữ liệu** trong `prepare_curriculum`, trước khi `experiments_neural_network` chia validation/test (`dataset.py:277-281`). Mẫu tổng hợp vì vậy có thể rơi vào tập test. Một mẫu SMOTE là nội suy giữa hai mẫu cùng lớp trong cùng quantile, tức nằm trong vùng của lớp đó, nên thường dễ phân loại hơn mẫu thật. Ngoài ra, SMOTE thêm mẫu thiểu số vào train làm dịch ngưỡng quyết định. Nhóm không dùng SMOTE (A04/doc 16).

**Thực nghiệm E5** (code tác giả, SP-Density, chỉ bật/tắt SMOTE, 30 lần ghép cặp theo seed):

| Tập | Có SMOTE | Không SMOTE | Δ (KTC 95%) | Mẫu tổng hợp trong pool | % test là mẫu tổng hợp | Có SMOTE, chỉ tính mẫu thật | Accuracy trên mẫu tổng hợp |
|---|---|---|---|---|---|---|---|
| Pima | 71.92 | 70.44 | +1.48 [−1.82, +4.86] | 59 / 827 | 7.3% | **70.37** | **92.8** |
| Cancer | 95.70 | 96.22 | −0.51 [−2.11, +1.00] | 15 / 472 | 3.9% | 95.49 | 100.0 |
| Haberman | 66.27 | 65.14 | +1.13 [−2.13, +4.40] | 0.9 / 307 | 0.1% | 66.23 | (1 lần) |
| Liver | 70.12 | 70.24 | −0.12 [−3.81, +3.45] | 1.0 / 346 | 0.2% | 70.16 | (2 lần) |
| New-Thyroid | SMOTE không kích hoạt (quantile nào cũng có lớp ≤ 3 mẫu) | | | 0 | 0% | | |

Đọc kết quả:

- Ở **Pima**, phần tăng +1.48 điểm của SMOTE **đến hoàn toàn từ các mẫu tổng hợp nằm trong test**: tính riêng trên mẫu thật thì 70.37, bằng mức không SMOTE (70.44). Mẫu tổng hợp được phân loại đúng 92.8%, so với khoảng 70% ở mẫu thật. Đây là hiệu ứng của thứ tự các bước trong pipeline, không phải của dữ liệu gốc.
- Ở Haberman và Liver, SMOTE của tác giả gần như không tạo mẫu nào (điều kiện "mọi lớp trong quantile > 3 mẫu" hiếm khi thỏa), nên **không thể** giải thích chênh lệch SP-D/SP-P so với SP ở hai tập này.
- Không ô nào có ý nghĩa thống kê riêng lẻ. Với n_test 28–66, 30 lần chạy chưa đủ để phát hiện hiệu ứng khoảng 1–1.5 điểm.

**Dấu hiệu trong số liệu paper.** Trong cùng đợt Dynamic, cùng nhánh code, (SP-D, SP-P) − SP của paper cao hơn của nhóm ở **9/10 tập** (trung bình 0.66 điểm, p = 0.006). Lệch lớn nhất là Haberman (−1.91) và Pima (−1.62). Pima khớp với E5; Haberman thì không, vì SMOTE không kích hoạt ở đó.

**Kết luận H7.** Ủng hộ một phần. SMOTE trước khi chia giải thích được khoảng 1.5 điểm ở Pima và có thể một phần ở Cancer, BCD, Clean1 (chưa đo). Nó **không** giải thích được quy luật ở Haberman. Phần còn lại có thể là nhiễu (H1) hoặc do số liệu paper được sinh từ một phiên bản code khác (xem §3.8).

### 3.8 H8: Môi trường chạy lại, và dấu hiệu code công bố không phải code sinh số liệu

**Thực nghiệm E2.** Nhánh SPL đưa vào `fit` một list các cột theo thứ tự trong file. Lúc dự đoán thì đưa vào một dict theo tên cột. Với Keras 3.4.1, đầu ra của mô hình khi nhận list **khớp với list đã sắp tên theo chữ cái**, không khớp với thứ tự vị trí:

| Tập | Thứ tự vị trí = thứ tự chữ cái? | max |list − dict| | max |list sắp chữ cái − dict| |
|---|---|---|---|
| Haberman, Pima, Cancer (C1..C9) | có | 0 | 0 |
| Banknote (variance, skewness, curtosis, entropy) | không | 0.284 | 0 |
| Clean1 (C1..C166) | không | 0.408 | 0 |
| Breast Cancer (D) (C1..C31) | không | 0.336 | 0 |

Ở ba tập cuối, SPL **huấn luyện trên cột bị hoán vị nhưng dự đoán trên cột đúng**. Đó là lý do lần chạy lại cho SPL chỉ đạt 53–63%. Các ô này (cùng NoCL New-Thyroid, §3.5) **không dùng được** để đối chiếu với paper. Lần chạy lại Breast Cancer (D) cũng thấp ở cả 3 nhánh không SPL (83–85% so với paper 96–97%); file của tác giả có thêm cột ID (32 cột), nhưng nguyên nhân cụ thể chưa được kiểm chứng.

**Suy luận.** README của tác giả ghi TensorFlow 2.17.0, tức Keras 3. Với môi trường đó, SPL trên Banknote không thể đạt 99.94% như paper. Cùng với §3.5 (NoCL New-Thyroid của code công bố ≈ 85%, paper 93.14%), đây là hai dấu hiệu độc lập cho thấy **số liệu paper được sinh bằng code hoặc môi trường khác bản công bố**. Vì vậy, cách so đáng tin hơn cả là giữa nhóm và paper theo mô tả trong bài, kèm các thí nghiệm cơ chế ở trên; lần chạy lại code công bố chỉ dùng được ở những ô đã kiểm là hợp lệ.

---

## 4. Thứ tự hiệu quả giữa các chiến lược

| Nhận định trong paper | Giải thích từ phân tích này |
|---|---|
| Curriculum (Density/Point) tốt hơn No Curriculum | Chênh lệch nằm trong mức nhiễu (§3.1). Phần có hệ thống phù hợp với việc baseline NoCL của tác giả bị bất lợi (batch một lớp, §3.5), không cần đến thứ tự dễ → khó. Nhóm dùng NoCL xáo ngẫu nhiên nên không thấy lợi thế này. Các đối chứng có kiểm soát của nhóm (`outputs/runs_paced_ddcl/`: curriculum có nhịp, thứ tự ngẫu nhiên, và thứ tự khó → dễ) không có khác biệt nào còn ý nghĩa sau Holm. |
| SP-DDCL tốt hơn Self-Paced | Trong code tác giả, ba nhánh SPL đều là huấn luyện xáo thường (§3.6), nên SP-D/SP-P chỉ khác SP ở SMOTE (§3.7). Phần đo được là khoảng 1.5 điểm ở Pima do mẫu tổng hợp nằm trong test; phần còn lại là nhiễu hoặc do phiên bản code khác. |
| Dynamic (SPL) ngang hoặc tốt hơn Static | Hai nhóm dòng đến từ hai đợt chạy khác nhau (§3.2). SPL của tác giả có lợi thế cài đặt so với nhánh tĩnh: không bỏ đuôi, xáo mỗi epoch (§3.5, §3.6). |
| Nhóm: SPL thấp hơn một chút ở Optical/ISOLET, ngang ở các tập nhỏ | SPL của nhóm lọc thật và replay, tốn khoảng 1.7–2× bước. Ở Optical, phần thiệt bằng đúng tác động của số bước (E8). |

---

## 5. Tổng hợp theo tập dữ liệu

| Tập | Chênh lệch nhóm − paper | Nguyên nhân chính (mức bằng chứng) |
|---|---|---|
| Haberman | +2.5 đến +5.5, cả 6 ô | Kiến trúc tác giả lớn, khớp nhiễu (mạnh, §3.3); NoCL tác giả bất lợi thêm (trung bình, §3.5); σ paper lớn do test 24 mẫu (§3.1) |
| New-Thyroid | −0.5 đến +2.5, không ý nghĩa | Nhiễu (n_test = 17); NoCL của đợt Static thấp tương đối (§3.5) |
| Cancer, Breast Cancer (D), Liver | ±1.5, riêng Liver SP-Point −2.9; không ý nghĩa | Nhiễu (§3.1) |
| Pima | −1.4 ở SP-D/SP-P, còn lại ≈ 0 | Mẫu SMOTE trong test của paper (+1.5, §3.7) |
| ISOLET | −0.7 đến −1.0, có ý nghĩa | Dữ liệu (−1.1) và kiến trúc (+1.0) bù trừ (§3.4); phần còn lại khoảng 1 điểm không tái lập được bằng chính code tác giả (92.6%) |
| Optical | −0.4 đến −0.7 chỉ ở SPL | SPL của nhóm tốn thêm khoảng 85% bước, overfit (mạnh, §3.6) |
| Clean1 | −0.8 đến +1.4, không ý nghĩa | Nhiễu |
| Banknote | +0.06 đến +0.12 (nhóm 100%) | Hiệu ứng trần; chỉ tương ứng khoảng 1 lỗi trên 8–15 lần chạy của paper, không còn ý nghĩa sau Holm. Ứng viên chưa kiểm: khoảng 6% mẫu lớp 1 bị bỏ ở đuôi trong nhánh tĩnh (§3.5) |

---

## 6. Giới hạn và việc còn mở

1. **ISOLET** còn khoảng 1 điểm chưa giải thích sau khi đã khớp dữ liệu và kiến trúc. Code tác giả cho 92.6% (8 lần), nên không dùng được để thu hẹp khoảng này.
2. Quy luật "SP-D/SP-P cao hơn SP" ở **Haberman** không giải thích được bằng code công bố (SMOTE không kích hoạt).
3. Tác động của **batch một lớp lên accuracy** (khác với lên loss) chưa được kiểm chứng trên code của đợt Static; pipeline nhóm cho kết quả không nhất quán (§3.5).
4. E5 chỉ đủ lực phát hiện hiệu ứng khoảng ≥ 3 điểm trên từng tập; các hiệu ứng khoảng 1–1.5 điểm cần nhiều lần chạy hơn.
5. Thí nghiệm E7/E8 dùng 10 seed (không phải 30) để tiết kiệm thời gian; các khác biệt được báo đều kèm KTC ghép cặp.

## 7. Tái lập

```
# Bảng ba nguồn và kiểm định
python tools/gap_analysis/summ_author.py <dir>        # three_way.csv
python tools/gap_analysis/stats.py <dir>              # welch.csv, σ nhị thức, Spearman
# Cơ chế trên code tác giả (môi trường ../.venv-author-tf)
../.venv-author-tf/Scripts/python.exe tools/gap_analysis/tf_checks.py <dir>                 # E1, E2
../.venv-author-tf/Scripts/python.exe tools/gap_analysis/author_ablation.py <out> Pima\ Indians\ Diabetes SP_DENSITY on 30   # E5/E6
../.venv-author-tf/Scripts/python.exe tools/gap_analysis/batch_purity.py
# Pipeline nhóm (ghi vào <dir>, không ghi vào outputs/)
.venv/Scripts/python.exe tools/gap_analysis/group_ablation.py <dir> isolet6238 no_curriculum author 200 0 9    # E7
.venv/Scripts/python.exe tools/gap_analysis/group_ablation.py <dir> optical_digits no_curriculum default 370 0 9  # E8
python tools/gap_analysis/analyze_ablations.py <dir>
```

Kết quả thô đã lưu: [`outputs/gap_analysis/`](../outputs/gap_analysis/).
