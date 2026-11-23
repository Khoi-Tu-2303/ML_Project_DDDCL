# Vì sao Table 3 (Standard Ensemble và DDCL Ensemble) của nhóm khác xa paper: lý thuyết và thực nghiệm kiểm chứng

Tài liệu nối tiếp [13_CODE_VS_PAPER.md](13_CODE_VS_PAPER.md) §5 và [18_RESULT_GAP_ANALYSIS.md](18_RESULT_GAP_ANALYSIS.md) (NN6 trên slide). Trước đây nhóm mới giải thích được vì sao σ của paper bằng 0: 30 lần chạy nạp lại cùng một trọng số. Tài liệu này giải thích phần còn lại: vì sao **mức** accuracy của ensemble trong paper cao hơn hẳn (Haberman 96.8%, Liver 97.1%, trong khi mô hình đơn lẻ chỉ khoảng 70%), và vì sao **thứ tự** DDCL Ensemble ≥ Standard Ensemble của paper không xuất hiện ở nhóm.

Bản tóm tắt các yếu tố và mức đóng góp: [22_ENSEMBLE_GAP_FACTORS.md](22_ENSEMBLE_GAP_FACTORS.md).

Ngày lập: 2026-11-20. Script chạy: [`tools/experiment/`](../tools/experiment/) (e1–e4, e6–e9); tổng hợp: [`tools/analysis/`](../tools/analysis/). Kết quả: [`outputs/ensemble_gap/`](../outputs/ensemble_gap/).

---

## 0. Kết luận ngắn

| # | Giả thuyết | Kết luận | Bằng chứng chính |
|---|---|---|---|
| G1 | Tập test cố định của Table 3 (`RealData/ensemble/<tập>_test.csv`) **không được tách khỏi** file train ensemble (`<tập>.csv`): 83–100% hàng test cũng nằm trong file train | **Xác nhận** (đọc file) | E1: 29/31, 31/34, 64/77, 22/22 hàng |
| G2 | Hai file được tạo bằng hai lần rút ngẫu nhiên **độc lập** từ dữ liệu đầy đủ, không phải "đầy đủ trừ test" | **Ủng hộ mạnh** | E1: "tách đúng" bị loại ở cả 4 tập; số chồng lấn khớp phân phối siêu bội (p = 0.07–1.0) |
| G3 | Với 600 epoch, các mạng của tác giả **ghi nhớ** hàng đã học; accuracy test của paper chủ yếu đo độ khớp tập train | **Xác nhận nhân quả** | E2: cùng code, cùng test, cùng kích thước train: chỉ đổi sang "tách đúng" thì DDCL Ensemble giảm 4–32 điểm, về đúng mức của nhóm |
| G4 | Hiện tượng không phụ thuộc code: mô hình của **nhóm** dưới giao thức của tác giả cũng đạt mức paper | **Xác nhận** | E3: một MLP (64, 32) đơn lẻ của nhóm đạt 94.5 / 90.0 / 88.7 / 99.1% |
| G5 | Ensemble 6 mạng khuếch đại hiệu ứng ghi nhớ (mỗi mạng thấy một 80% khác nhau của file) nên DDCL Ensemble > từng thành viên và > Standard Ensemble | **Ủng hộ** | E5: mức tăng của ensemble so với thành viên là +4.3 đến +7.4 điểm ở A, so với 0 đến +2.2 ở B (trừ New-Thyroid) |
| G6 | Standard Ensemble thấp hơn trong paper vì SVM (C = 1) không ghi nhớ, và hòa 1–1 luôn chọn **nhãn nhỏ nhất** | **Ủng hộ** | E2/E3; ở A, P(DDCL ≥ Std) = 1.00 ở cả 4 tập |
| G7 | Code phát hành có lỗi SVM nhiều lớp (chuẩn hóa cả cột nhãn) và mạng NoCL học theo khối lớp | **Xác nhận**, nhưng chỉ giải thích lần chạy lại, **không** giải thích được Standard Ensemble của paper ở New-Thyroid | E2: Std New-Thyroid = 68.2% thay vì 95.5% |

**Một câu:** Table 3 của paper và của nhóm đo hai đại lượng khác nhau. Paper đo accuracy trên một tập test mà khoảng 90% số hàng đã có trong dữ liệu huấn luyện, với một lần chạy. Nhóm đo khả năng tổng quát hóa trên tập test tách rời, lấy trung bình 30 lần. Khi cho code của tác giả chạy trên tập train tách rời đúng cách, kết quả rơi về mức của nhóm. Khi cho mô hình của nhóm dùng file của tác giả, kết quả lên tới mức của paper.

> **Lưu ý về cách hiểu.** Điểm G1 **không** phải chuyện bản sao (duplicate) vốn có trong benchmark. Nhóm vẫn coi bản sao là đặc tính của bộ dữ liệu, không phải khuyết tật. New-Thyroid và Pima không có hàng trùng nào, vậy mà 100% và 83% hàng test vẫn nằm trong file train. Ở điều kiện đối chứng B, nhóm **giữ nguyên** mọi bản sao tự nhiên và chỉ bỏ phần chồng lấn do cách tạo file. Vì vậy đây là khác biệt **giao thức đánh giá**: tập test của Table 3 không được giữ riêng.

---

## 1. Hiện tượng cần giải thích

| Tập | Chiến lược | Paper | Paper dưới dạng số mẫu | Nhóm (30 seed) | Δ |
|---|---|---|---|---|---|
| Haberman | Standard | 90.323 | 28/31 | 74.73 ± 5.36 | −15.6 |
| | DDCL | 96.774 | 30/31 | 69.25 ± 6.38 | −27.5 |
| Liver | Standard | 85.294 | 29/34 | 67.43 ± 6.35 | −17.9 |
| | DDCL | 97.059 | 33/34 | 68.10 ± 6.76 | −29.0 |
| Pima | Standard | 87.013 | 67/77 | 72.77 ± 4.66 | −14.2 |
| | DDCL | 88.312 | 68/77 | 71.08 ± 6.43 | −17.2 |
| New-Thyroid | Standard | 95.455 | 21/22 | 94.85 ± 4.74 | −0.6 |
| | DDCL | 100.000 | 22/22 | 95.76 ± 4.46 | −4.2 |
| Breast Cancer (D) / Cancer | cả hai | 100.000 | – | 96.1–96.6 | −3.4 đến −3.9 |

Bốn dấu hiệu bất thường trong paper:
1. σ = 0.000 ở mọi ô (đã giải thích: NN6, nạp lại cùng một trọng số).
2. Ensemble cao hơn mô hình đơn lẻ tốt nhất của chính paper tới 28 điểm (Haberman: dòng tốt nhất của Table 1 là 69.167 ± 10.353, ensemble 96.774). Ensemble của các mô hình có tương quan cao hiếm khi tăng nhiều như vậy (xem §2.4).
3. Haberman 96.8% vượt xa mức trần thường gặp của tập này (khoảng 73–77% trong tài liệu; ngay cả lần chạy tốt nhất trong Table 1 cũng chỉ 87.5%).
4. Mẫu số trùng đúng kích thước các file `_test.csv` trong repo (31, 34, 77, 22), nên các số trong Table 3 được tính trên chính các file đó.

---

## 2. Lý thuyết

### 2.1 Phân rã accuracy theo hàng "đã học" và "chưa thấy"

Cho tập test $T$ gồm $n$ hàng, mô hình $h$ được huấn luyện trên $D$. Đặt $T_s = \{(x_i, y_i) \in T : x_i \in D\}$ và $f = |T_s|/n$. Khi đó

$$\mathrm{Acc}_T(h) \;=\; f\cdot \mathrm{Acc}_{T_s}(h) \;+\; (1-f)\cdot \mathrm{Acc}_{T\setminus T_s}(h).$$

* $\mathrm{Acc}_{T\setminus T_s}$ là ước lượng không chệch của khả năng tổng quát hóa $1 - R(h)$ khi các hàng đó độc lập với $D$.
* $\mathrm{Acc}_{T_s}$ gần bằng độ khớp tập huấn luyện. Với mạng đủ lớn, huấn luyện đủ lâu, đại lượng này tiến về 1 (chỉ bị giới hạn bởi các điểm cùng đặc trưng nhưng khác nhãn).

Khi $f$ gần 0 (tách đúng), $\mathrm{Acc}_T$ đo tổng quát hóa. Khi $f \approx 0.9$, $\mathrm{Acc}_T \approx 0.9 \cdot 1 + 0.1 \cdot 0.7 = 0.97$ dù mô hình không tổng quát hóa tốt hơn. Đó đúng là các số Haberman 96.8 và Liver 97.1.

### 2.2 Cách tạo file quyết định $f$

Nếu test gồm $n$ hàng rút từ $N$ hàng, và file train là $N-n$ hàng rút **độc lập** (không loại các hàng test), thì số hàng test nằm trong train tuân theo phân phối siêu bội $\mathrm{Hypergeom}(N, N-n, n)$, với $\mathbb{E}[f] = (N-n)/N \approx 0.9$. Nếu tách đúng ($D = \text{full} \setminus T$), $f$ chỉ bằng tỷ lệ hàng test có bản sao tự nhiên trong benchmark.

Thêm một tầng nữa: code tác giả lấy ngẫu nhiên 20% của file train làm validation (`curriculum_lib.py:238`), nên mỗi mạng chỉ thực sự học khoảng $0.8 f$ số hàng test.

### 2.3 Vì sao 600 epoch và kiến trúc theo từng tập làm hiện tượng mạnh lên

Mạng của tác giả được tinh chỉnh theo từng tập và có số tham số rất lớn so với số mẫu học. Haberman: 190 913 tham số cho khoảng 220 mẫu (gấp 868 lần). Liver: 76 529 tham số cho khoảng 248 mẫu (gấp 308 lần). Mạng quá tham số hóa có thể khớp hoàn toàn tập huấn luyện, kể cả khi nhãn là ngẫu nhiên (Zhang và cộng sự, 2017, *Understanding deep learning requires rethinking generalization*). Table 3 dùng 600 epoch, gấp 3 lần Table 1, nên độ khớp trên hàng đã học tiếp tục tăng, trong khi accuracy trên hàng chưa thấy không tăng (E5, hình 2).

### 2.4 Vì sao ensemble của paper tăng mạnh so với thành viên

Theo phân rã "ambiguity" của Krogh và Vedelsby (1995), mức tăng của ensemble so với thành viên trung bình bằng độ đa dạng của các thành viên. Khi test tách rời, 6 mạng học cùng dữ liệu nên mắc lỗi giống nhau, mức tăng nhỏ. Đây là điều nhóm quan sát được: ensemble xấp xỉ mô hình đơn lẻ.

Dưới giao thức của tác giả còn có thêm một nguồn "đa dạng" khác. Mỗi mạng có một validation 20% ngẫu nhiên riêng, nên một hàng test nằm trong file train được mỗi mạng học với xác suất 0.8, độc lập giữa các mạng. Số mạng đã học hàng đó tuân theo $\mathrm{Bin}(6, 0.8)$:

$$P(\ge 4 \text{ trên } 6 \text{ mạng đã học}) = 0.901,\qquad P(\ge 3) = 0.983.$$

Nghĩa là bỏ phiếu đa số của 6 mạng "nhớ" được nhiều hàng test hơn bất kỳ mạng đơn lẻ nào (khoảng 98% so với 80%). Mức tăng này không phải tổng quát hóa tốt hơn, mà là độ phủ ghi nhớ được ghép lại.

### 2.5 Vì sao Standard Ensemble của paper thấp hơn DDCL Ensemble

Standard Ensemble gồm 1 NN và 1 SVM RBF (C = 1, `gamma='scale'`).
* SVM với C = 1 là mô hình có chính quy hóa, không nội suy dữ liệu huấn luyện. Ở điều kiện A, SVM chỉ đạt 83.9 / 64.7 / 75.3% (Haberman / Liver / Pima), trong khi mỗi mạng đạt khoảng 88–90%.
* Với 2 thành viên, mọi bất đồng đều là hòa 1–1. Code tác giả dùng `DataFrame.mode(axis='columns')[0]` (`curriculum_lib.py:434–435`), tức luôn chọn **nhãn nhỏ nhất**. Vì vậy khi NN đã nhớ đúng mà SVM sai, kết quả có thể bị kéo về lớp 0.

Do đó, dưới giao thức A: DDCL Ensemble (6 mạng cùng ghi nhớ) > Standard Ensemble (1 mạng ghi nhớ + 1 SVM không ghi nhớ + luật hòa thiên về lớp 0).

### 2.6 Vì sao thứ tự đảo ngược ở nhóm

Ở nhóm, test tách rời ($f \approx 0$), nên không có hiệu ứng nào ở §2.4–2.5. Hai chi tiết cài đặt của nhóm còn đẩy Standard lên:
1. Hòa phiếu chọn lớp có **prior train cao hơn** (A09/D09), tức là lớp đa số. Trên dữ liệu lệch lớp như Haberman (73.5% lớp đa số), luật này tăng accuracy.
2. 6 mạng của DDCL Ensemble dùng **cùng khởi tạo** theo seed ([13](13_CODE_VS_PAPER.md) §6.3), nên tỷ lệ bất đồng thấp, ensemble gần như bằng một mạng. **E8 không ủng hộ ý này như một nguyên nhân:** cho 6 mạng khởi tạo độc lập hầu như không đổi accuracy ở cả hai giao thức (§3 E8). Tỷ lệ bất đồng thấp là do dữ liệu huấn luyện giống nhau, không phải do khởi tạo.

### 2.7 σ = 0

Không đổi so với NN6: 600 epoch chỉ chạy được qua `train_and_save` (một file trọng số cho mỗi chiến lược), sau đó `load_and_predict` nạp lại cùng trọng số 30 lần trên cùng tập test. SVM thì tất định. Vì vậy mỗi ô của Table 3 là **một** lần rút ngẫu nhiên. Ở E2, khi huấn luyện lại cho từng seed, σ của DDCL Ensemble dưới giao thức A là 1.2–2.8 điểm.

---

## 3. Thực nghiệm kiểm chứng

Tất cả đều ghi vào `outputs/ensemble_gap/`, không đụng vào các thư mục kết quả chính thức, và không sửa file nào trong `ML/DDCL`.

### E1. Kiểm toán file ensemble của tác giả ([`ensemble_test_overlap_audit.py`](../tools/experiment/ensemble_test_overlap_audit.py))

So khớp từng hàng (giá trị làm tròn 6 chữ số) giữa `ensemble/<tập>_test.csv`, `ensemble/<tập>.csv` và `ecols/<tập>.csv`.

| Tập | N | n test | Hàng test nằm trong file train | Do bản sao tự nhiên | E[chồng lấn] nếu rút độc lập | p (H_indep) | "Tách đúng" khả dĩ? | 1-NN, file tác giả | 1-NN, tách đúng | Paper DDCL |
|---|---|---|---|---|---|---|---|---|---|---|
| Haberman | 306 | 31 | **29 (93.5%)** | 4 | 27.9 | 0.73 | không | **100.0** | 74.2 | 96.774 (30/31) |
| Liver | 345 | 34 | **31 (91.2%)** | 3 | 30.6 | 1.00 | không | **97.1** | 73.5 | 97.059 (33/34) |
| Pima | 768 | 77 | **64 (83.1%)** | 0 | 69.3 | 0.07 | không | **96.1** | 75.3 | 88.312 (68/77) |
| New-Thyroid | 215 | 22 | **22 (100%)** | 0 | 19.7 | 0.16 | không | **100.0** | 95.5 | 100.000 (22/22) |

* File train luôn là tập con của dữ liệu đầy đủ, có đúng $N-n$ hàng, nhưng **không** bằng "đầy đủ trừ test" ở tập nào.
* Optical có file `_test.csv` riêng (1797 hàng, bộ test gốc của UCI) và không chồng lấn với train. Điều này cho thấy chồng lấn chỉ xảy ra ở các tập mà tác giả tự chia.
* Bộ tra bảng 1-NN không học gì đạt 96–100% trên file của tác giả, nghĩa là tập test này phần lớn đo khả năng **tra lại** dữ liệu đã thấy.

### E2. Chạy lại Table 3 bằng nguyên văn code tác giả, có đối chứng nhân quả ([`author_code_ensemble.py`](../tools/experiment/author_code_ensemble.py))

* Gọi `curriculum_lib.experiments_neural_network(..., 'train_and_save', ensemble_mode=True)`: 600 epoch, 6 chiến lược. SVM gọi `experiments_svm(use_ensemble=True)`. Ensemble dùng đúng luật `mode()[0]` của tác giả.
* Hai điều kiện, **cùng tập test cố định, cùng kích thước train**, mỗi điều kiện gồm 10 seed × 4 tập × (6 mạng + 1 SVM), tổng cộng 2 điều kiện là 560 lần huấn luyện:
  * **A (author):** train là `ensemble/<tập>.csv` như tác giả phát hành.
  * **B (complement):** train là dữ liệu đầy đủ trừ đúng các hàng test (multiset). Giữ nguyên bản sao tự nhiên.
* Dụng cụ đo thêm (không đổi thuật toán): dự đoán test ở các epoch 25…600, và ghi lại hàng nào thực sự nằm trong `training_df` của từng mạng.

**Kết quả** ([`e5_table3_comparison.md`](../outputs/ensemble_gap/e5_table3_comparison.md), hình 1):

| Tập | Nguồn | DDCL Ensemble | Standard Ensemble | P(1 lần ≥ số paper, DDCL) | P(DDCL ≥ Std) |
|---|---|---|---|---|---|
| Haberman | Paper (1 lần) | 96.77 | 90.32 | | |
| | **Code tác giả, A** | **96.13 ± 2.81** [93.5–100] | 81.61 ± 7.22 [74.2–93.5] | 0.50 | 1.00 |
| | Code tác giả, B | 78.39 ± 3.55 | 65.81 ± 4.83 | 0.00 | 1.00 |
| | Nhóm | 69.25 ± 6.27 | 74.73 ± 5.27 | 0.00 | 0.17 |
| Liver | Paper | 97.06 | 85.29 | | |
| | **Code tác giả, A** | **96.47 ± 1.18** [94.1–97.1] | **87.06 ± 4.59** | 0.80 | 1.00 |
| | Code tác giả, B | 64.12 ± 4.52 | 63.53 ± 3.53 | 0.00 | 0.80 |
| | Nhóm | 68.10 ± 6.64 | 67.43 ± 6.24 | 0.00 | 0.60 |
| Pima | Paper | 88.31 | 87.01 | | |
| | **Code tác giả, A** | **92.21 ± 1.54** [89.6–94.8] | **86.36 ± 2.68** | 1.00 | 1.00 |
| | Code tác giả, B | 70.00 ± 1.88 | 69.48 ± 3.73 | 0.00 | 0.60 |
| | Nhóm | 71.08 ± 6.33 | 72.77 ± 4.58 | 0.00 | 0.30 |
| New-Thyroid | Paper | 100.00 | 95.45 | | |
| | **Code tác giả, A** | **99.55 ± 1.36** [95.5–100] | 68.18 (lỗi SVM, §4.3) | 0.90 | 1.00 |
| | Code tác giả, B | 95.45 ± 0.00 | 68.18 | 0.00 | 1.00 |
| | Nhóm | 95.76 ± 4.38 | 94.85 ± 4.66 | 0.37 | 0.90 |

Đọc bảng:
* **Mức DDCL Ensemble của paper được tái lập** dưới A. Ở Liver, seed 0 cho đúng 97.06 / 85.29, trùng từng chữ số với paper. Số paper nằm trong khoảng [min, max] của A ở cả 4 tập.
* **Chỉ đổi giao thức** từ A sang B, với cùng code, cùng tập test và cùng số hàng train, DDCL Ensemble giảm 17.7 (Haberman), 32.4 (Liver), 22.2 (Pima) và 4.1 điểm (New-Thyroid), rơi về đúng vùng của nhóm. Đây là bằng chứng nhân quả.
* **Thứ tự của paper** (DDCL ≥ Std) xuất hiện ở 100% số lần chạy dưới A. Dưới B và ở nhóm, thứ tự này không ổn định.

**Phân rã theo loại hàng** (code tác giả, 600 epoch, trung bình 10 seed × 6 chiến lược; [`e5_row_type_accuracy.csv`](../outputs/ensemble_gap/e5_row_type_accuracy.csv)):

| Tập | Điều kiện | Tỷ lệ hàng test mạng đã học | Acc. trên hàng đã học | Acc. trên hàng chưa thấy | Acc. thành viên |
|---|---|---|---|---|---|
| Haberman | A | 0.77 | 0.94 | 0.71 (val) | 0.90 |
| | B | 0.10* | 0.97 | 0.73 | 0.76 |
| Liver | A | 0.74 | **1.00** | 0.59 | 0.89 |
| | B | 0.07* | 1.00 | 0.61 | 0.64 |
| Pima | A | 0.67 | **0.99** | 0.62 | 0.88 |
| | B | 0 | – | 0.68 | 0.68 |
| New-Thyroid | A | 0.80 | 0.96 | 0.92 (val) | 0.95 |
| | B | 0 | – | 0.90 | 0.90 |

\* bản sao tự nhiên của benchmark, được giữ nguyên ở B.

Accuracy trên hàng **chưa thấy** gần như bằng nhau giữa A và B, và bằng mức của nhóm. Toàn bộ phần chênh lệch nằm ở hàng **đã học**.

### E3. Chiều ngược lại: mô hình của nhóm dưới giao thức tác giả ([`group_model_author_protocols.py`](../tools/experiment/group_model_author_protocols.py))

Dùng `create_mlp_model` (64, 32) của nhóm, Adam 1e-3, batch 32, 600 epoch, SVM RBF C = 1. Mỗi giao thức 10 seed. Ba giao thức: A (file tác giả), B (tách đúng, cùng tập test), G (phân tầng 70/20/10 như pipeline nhóm).

| Tập | NN đơn lẻ, A | NN đơn lẻ, B | NN đơn lẻ, G | Std (luật hòa tác giả), A | Paper Std |
|---|---|---|---|---|---|
| Haberman | **94.5** | 78.4 | 65.5 | **90.0** | 90.3 |
| Liver | **90.0** | 62.9 | 70.3 | **87.4** | 85.3 |
| Pima | **88.7** | 66.5 | 73.9 | 83.2 | 87.0 |
| New-Thyroid | **99.1** | 95.5 | 96.8 | **95.5** | 95.5 |

* Chỉ **một** mạng của nhóm, dưới giao thức A, đã bằng hoặc vượt DDCL Ensemble của paper ở Pima, và gần bằng ở các tập khác. Như vậy curriculum hay code không phải nguyên nhân.
* Standard Ensemble của nhóm dưới A (với NN học dữ liệu đã xáo và SVM gán nhãn đúng) cho **90.0 / 87.4 / 83.2 / 95.5**, rất gần số Standard của paper (90.3 / 85.3 / 87.0 / 95.5). Ở New-Thyroid, số này trùng khớp đúng.
* Ở G, mạng của nhóm cho 65.5 / 70.3 / 73.9 / 96.8, đúng vùng kết quả chính thức của nhóm.
* Lưu ý: ở Haberman, B (78.4) cao hơn G (65.5). Tập test cố định của tác giả có 83.9% lớp đa số, so với 73.5% trên toàn bộ dữ liệu. Chi tiết này chỉ để mô tả. Phép so A với B giữ nguyên tập test, nên không bị ảnh hưởng.

### E4. Mô phỏng cách tạo file cho cả 6 tập ([`ensemble_file_construction_sim.py`](../tools/experiment/ensemble_file_construction_sim.py))

Repo không có file ensemble cho Breast Cancer (D) và Cancer. Nhóm mô phỏng 1000 lần cách tạo "rút độc lập" (H_indep) và cách "tách đúng", rồi đo bằng bộ tra bảng 1-NN:

| Tập | Chồng lấn (H_indep) | 1-NN, H_indep [5%, 95%] | 1-NN, tách đúng [5%, 95%] | Paper DDCL | P(1-NN ≥ paper): H_indep / tách đúng |
|---|---|---|---|---|---|
| Breast Cancer (D) | 0.90 | 99.6 [98.2, 100] | 95.5 [91.2, 100] | 100 | 0.78 / 0.06 |
| Cancer | 0.94 | 99.7 [97.8, 100] | 96.1 [91.3, 100] | 100 | 0.86 / 0.14 |
| Haberman | 0.91 | 95.2 [87.1, 100] | 65.8 [51.6, 77.4] | 96.8 | 0.53 / 0.00 |
| Liver | 0.91 | 96.4 [91.2, 100] | 62.3 [47.1, 76.5] | 97.1 | 0.65 / 0.00 |
| Pima | 0.90 | 96.9 [93.5, 100] | 70.5 [62.3, 77.9] | 88.3 | 1.00 / 0.00 |
| New-Thyroid | 0.90 | 99.6 [95.5, 100] | 96.6 [90.9, 100] | 100 | 0.93 / 0.45 |

Các số 100% của paper ở Breast Cancer và Cancer phù hợp với cùng cơ chế: dưới H_indep, chỉ một bộ tra bảng cũng đạt 100% trong 78–86% số lần. Đây là **suy luận từ mô phỏng**, chưa kiểm chứng trực tiếp được vì thiếu file.

### E5. Kiểm tra lý thuyết, vai trò của epoch, luật hòa ([`author_code_ensemble_analyze.py`](../tools/analysis/author_code_ensemble_analyze.py))

**Dự báo của §2.1.** Lấy $f$ và accuracy trên hàng đã học từ A, accuracy tổng quát hóa từ B, rồi dự báo accuracy thành viên ở A:

| Tập | f | Acc. hàng đã học (A) | Tổng quát hóa (B) | Dự báo | Quan sát |
|---|---|---|---|---|---|
| Haberman | 0.768 | 0.939 | 0.762 | 0.898 | 0.903 |
| Liver | 0.741 | 0.996 | 0.642 | 0.905 | 0.891 |
| Pima | 0.666 | 0.987 | 0.679 | 0.884 | 0.879 |
| New-Thyroid | 0.798 | 0.960 | 0.898 | 0.948 | 0.952 |

Sai số dự báo ≤ 1.4 điểm ở cả 4 tập. Phân rã tuyến tính giải thích gần như toàn bộ accuracy quan sát được.

**Mức tăng của ensemble so với thành viên trung bình (§2.4):**

| Tập | A: ensemble − thành viên | B: ensemble − thành viên |
|---|---|---|
| Haberman | 96.1 − 90.3 = **+5.8** | 78.4 − 76.2 = +2.2 |
| Liver | 96.5 − 89.1 = **+7.4** | 64.1 − 64.2 = −0.1 |
| Pima | 92.2 − 87.9 = **+4.3** | 70.0 − 67.9 = +2.1 |
| New-Thyroid | 99.6 − 95.2 = +4.4 | 95.5 − 89.9 = +5.6 |

Ở 3 tập nhị phân, mức tăng dưới A (+4.3 đến +7.4) lớn hơn hẳn dưới B (−0.1 đến +2.2), đúng như dự đoán về độ phủ ghi nhớ. New-Thyroid là ngoại lệ: mức tăng ở cả hai điều kiện đến từ việc 2 thành viên yếu (NoCL 73%, CL-Point 81% ở B) bị 4 thành viên còn lại át phiếu.

**Vai trò của 600 epoch** ([`fig_epoch_memorization.png`](../outputs/ensemble_gap/fig_epoch_memorization.png)). Ở A, accuracy trên hàng đã học tăng theo epoch: Liver 78 → 99.6%, Pima 82 → 98.8%. Accuracy trên hàng chưa học thì đứng yên hoặc giảm (Haberman 85 → 80%). DDCL Ensemble ở epoch 200 so với 600 (A): 93.5 → 96.1 (Haberman), 96.2 → 96.5 (Liver), 91.4 → 92.2 (Pima). Như vậy 600 epoch đóng góp thêm 0.3–2.6 điểm. Phần lớn khoảng cách đã có từ trước, do chồng lấn.

### E6. Thống kê train / val / test của code tác giả, loại trừ bản sao vốn có ([`author_split_stats.py`](../tools/experiment/author_split_stats.py))

Chạy nguyên văn phần chuẩn bị dữ liệu của `experiments_neural_network` (dòng 230–281) rồi dừng trước khi huấn luyện; 20 seed × 6 chiến lược × 2 chế độ. Đầy đủ bảng ở [`e6_split_stats.md`](../outputs/ensemble_gap/e6_split_stats.md). Ba cách loại trừ bản sao vốn có của benchmark:
* **definite:** chỉ đếm hàng test có giá trị **duy nhất** trong dữ liệu đầy đủ; nếu nó nằm trong train thì chắc chắn là cùng một hàng vật lý.
* **pigeonhole:** chặn dưới số hàng vật lý dùng chung giữa hai file, $\sum_r \max(0,\, c_{train}(r)+c_{test}(r)-c_{full}(r))$.
* **đối chứng:** chế độ đơn lẻ của tác giả chia theo chỉ số hàng nên các tập rời nhau về mặt vật lý; mọi trùng giá trị ở đó chỉ có thể là bản sao vốn có.

**Mức file** (test file so với train file):

| Tập | Train file | Test file | Hàng test trùng giá trị với train (naive) | Test có giá trị duy nhất / trong đó nằm trong train (definite) | Chặn dưới hàng vật lý dùng chung |
|---|---|---|---|---|---|
| Haberman | 275 | 31 | 29 | 27 / 26 | **29** |
| Liver | 311 | 34 | 31 | 31 / 28 | **31** |
| Pima | 691 | 77 | 64 | 77 / 64 | **64** |
| New-Thyroid | 193 | 22 | 22 | 22 / 22 | **22** |

Chặn dưới bằng đúng số naive ở cả 4 tập: toàn bộ chồng lấn đều là hàng vật lý dùng chung, không có hàng nào có thể quy cho bản sao vốn có. Một phép chia rời nhau sẽ cho 0.

**Từng phần trong lúc chạy của tác giả** (chiến lược NO_CL, không SMOTE, trung bình 20 seed):

| Tập | Train file | Val (20%) | training_df | Hàng thực sự học / epoch | Test | Test ∩ training_df | Test chỉ ở val | Test không ở train lẫn val | Test ∩ hàng thực sự học |
|---|---|---|---|---|---|---|---|---|---|
| Haberman | 275 | 55 | 220 | 192 | 31 | 23,1 (74,5%) | 6,0 | 2,0 | 18,1 (58,4%) |
| Liver | 311 | 62 | 249 | 224 | 34 | 25,0 (73,5%) | 6,0 | 3,0 | 23,9 (70,3%) |
| Pima | 691 | 138 | 553 | 544 | 77 | 52,6 (68,3%) | 11,3 | 13,0 | 52,6 (68,3%) |
| New-Thyroid | 193 | 39 | 154 | 128 | 22 | 17,9 (81,4%) | 4,2 | 0,0 | 12,9 (58,6%) |

**Đối chứng** (chế độ đơn lẻ `train_and_predict`, chia theo chỉ số): test ∩ training_df là 1,8 / 24 (Haberman), 0,3 / 28 (Liver), 0 / 61 (Pima), 0 / 17 (New-Thyroid). Đó là mức của bản sao vốn có (Haberman có 17 hàng thừa, Liver 4, hai tập còn lại không có), và ở val ∩ training_df số hàng có giá trị duy nhất bằng 0 ở cả 4 tập. Mức này thấp hơn nhiều so với 68–81% ở chế độ ensemble.

**Điều chỉnh cho E2.** `drop_remainder=True` làm rơi $n \bmod 32$ hàng cuối của `training_df` ở 3 chiến lược không SPL (tf.data không xáo), nên mạng không bao giờ học các hàng đó. Với NO_CL, số hàng test "đã học" giảm từ 23,1 xuống 18,1 (Haberman) và từ 17,9 xuống 12,9 (New-Thyroid). Ba chiến lược SPL giữ nguyên phần dư. Cột `frac_trained` của E2 tính theo `training_df`, nên hơi cao với NO_CL, CL-Density, CL-Point và accuracy trên "hàng đã học" hơi bị pha loãng. Kết luận A so với B không đổi vì nó dựa trên việc đổi file train, nhưng phép phân rã ở §3 E5 chưa dùng mốc "thực sự học".

### E7. Pipeline của nhóm đọc hai file của tác giả ([`group_pipeline_on_author_files.py`](../tools/experiment/group_pipeline_on_author_files.py))

Giữ nguyên pipeline nhóm (`execute_single_run`, 6 chiến lược, MLP (64, 32), 600 epoch, `configs/ensemble.yaml`, `evaluate_ddcl_6strategy_ensemble`, `evaluate_standard_paper_baseline` với hòa phiếu theo prior). Chỉ vá nguồn dữ liệu: mỗi hàng của train file và test file có ID riêng nên giá trị trùng vẫn được giữ. Val = 20% hàng ngẫu nhiên của train file. 10 seed mỗi ô. A: train = file tác giả; B: train = đầy đủ trừ hàng test (cùng tập test cố định); G: chia phân tầng 70/20/10 hiện tại của nhóm (30 seed, `outputs/ensemble`).

| Tập | Giao thức | DDCL Ensemble | Standard Ensemble | Hàng test có giá trị trong train mạng nhận | P(DDCL ≥ Std) |
|---|---|---|---|---|---|
| Haberman | **A** | **95,81 ± 3,06** | **87,42 ± 2,82** | 0,75 | 1,00 |
| | B | 79,03 ± 5,74 | 79,03 ± 1,70 | 0,11 | 0,50 |
| | G (hiện tại) | 69,25 ± 6,38 | 74,73 ± 5,36 | | 0,17 |
| | Paper | 96,77 | 90,32 | | |
| Liver | **A** | **90,59 ± 3,87** | **70,29 ± 4,89** | 0,76 | 1,00 |
| | B | 63,24 ± 3,98 | 57,94 ± 2,42 | 0,07 | 0,90 |
| | G | 68,10 ± 6,76 | 67,43 ± 6,35 | | 0,60 |
| | Paper | 97,06 | 85,29 | | |
| Pima | **A** | **88,18 ± 2,56** | **83,25 ± 2,33** | 0,68 | 1,00 |
| | B | 66,62 ± 3,00 | 70,65 ± 2,82 | 0,00 | 0,10 |
| | G | 71,08 ± 6,43 | 72,77 ± 4,66 | | 0,30 |
| | Paper | 88,31 | 87,01 | | |
| New-Thyroid | **A** | **99,09 ± 1,92** | **95,45 ± 0,00** | 0,81 | 1,00 |
| | B | 95,00 ± 1,44 | 95,00 ± 1,44 | 0,00 | 1,00 |
| | G | 95,76 ± 4,46 | 94,85 ± 4,73 | | 0,90 |
| | Paper | 100,00 | 95,46 | | |

* Đọc hai file của tác giả (A) đưa DDCL Ensemble của nhóm lên +26,6 / +22,5 / +17,1 / +3,3 điểm so với G, và Standard lên +12,7 / +2,9 / +10,5 / +0,6. So với paper, DDCL còn thiếu 1,0 / 6,5 / 0,1 / 0,9 điểm và Standard thiếu 2,9 / 15,0 / 3,8 / 0,0 điểm.
* So sánh có kiểm soát là A với B (cùng pipeline, cùng tập test, chỉ đổi file train): DDCL giảm 16,8 / 27,4 / 21,6 / 4,1 điểm và Standard giảm 8,4 / 12,4 / 12,6 / 0,5 điểm. G dùng tập test khác nên không so thẳng với A và B được.
* Thứ tự DDCL ≥ Standard của paper xuất hiện ở 10/10 seed trong A ở cả 4 tập, và không ổn định ở B và G.
* Khoảng thiếu còn lại: Liver DDCL (90,6 so với 97,1) có thể liên quan đến kiến trúc nhỏ hơn của nhóm (64, 32) so với mạng tinh chỉnh của tác giả, chưa kiểm. Liver Standard (70,3 so với 85,3) khớp với luật hòa phiếu: ở E5, cùng dự đoán nhưng hòa theo nhãn nhỏ nhất (luật tác giả) cho 87,1 và hòa theo prior (luật nhóm) cho 67,1.
* Trong A, 6 mạng của nhóm dùng chung khởi tạo và chung validation split nên bất đồng chỉ 0,00–0,03 và ensemble chỉ hơn thành viên trung bình −0,6 đến +1,1 điểm, so với +4,3 đến +7,4 ở code tác giả (E5). E8 bên dưới tách riêng hai yếu tố này: chính validation split riêng của từng thành viên tạo ra phần chênh lệch đó, không phải khởi tạo.

### E8. Khởi tạo ngẫu nhiên độc lập giữa các thành viên ([`ensemble_member_independence.py`](../tools/experiment/ensemble_member_independence.py))

Code tác giả không đặt seed nào, nên 6 mạng khởi tạo độc lập, và mỗi mạng có validation split 20% riêng. Pipeline nhóm cho cả 6 mạng cùng khởi tạo và cùng split. E8 đổi từng yếu tố một trong pipeline nhóm (240 lượt ensemble, 10 seed, 600 epoch, 4 tập × 2 giao thức):
* **S** (cơ sở = E7): khởi tạo chung, split chung.
* **I:** khởi tạo độc lập, split chung. `runner.create_mlp_model` được vá để ép seed khởi tạo trọng số riêng cho từng thành viên; thứ tự curriculum và split không đổi.
* **V:** khởi tạo chung, split độc lập (mỗi thành viên rút lại validation 20% riêng).
* **IV:** cả hai độc lập, giống cách code tác giả chạy.

DDCL Ensemble, trung bình 10 seed. Δ = chênh lệch so với S, ghép cặp theo seed:

| Giao thức | Tập | S | I: init độc lập | V: split độc lập | IV: cả hai |
|---|---|---|---|---|---|
| **A** | Haberman | 95,81 | 95,81 (Δ 0,0) | 97,42 (+1,6) | 97,74 (+1,9) |
| | Liver | 90,59 | 90,88 (+0,3) | **95,59 (+5,0)** | **95,88 (+5,3)** |
| | Pima | 88,18 | 88,18 (0,0) | **92,86 (+4,7)** | **91,82 (+3,6)** |
| | New-Thyroid | 99,09 | 99,09 (0,0) | 99,55 (+0,5) | 100,00 (+0,9) |
| **B** | Haberman | 79,03 | 76,45 (−2,6) | 78,06 (−1,0) | 77,74 (−1,3) |
| | Liver | 63,24 | 63,82 (+0,6) | 63,24 (0,0) | 64,12 (+0,9) |
| | Pima | 66,62 | 67,79 (+1,2) | 66,75 (+0,1) | 68,57 (+1,9) |
| | New-Thyroid | 95,00 | 95,00 (0,0) | 95,45 (+0,5) | 95,45 (+0,5) |

Trung bình qua 4 tập: Δ của I là +0,07 điểm ở A và −0,21 ở B. Δ của V và IV là khoảng +2,9 ở A và khoảng 0 đến +0,5 ở B. Bất đồng giữa các thành viên: S 0,019, I 0,030, V và IV khoảng 0,085 ở A (ở B: 0,053 → 0,080 → 0,10–0,11). Mức tăng của ensemble so với thành viên trung bình: S +0,15, I +0,38, V +3,6, IV +3,5 điểm ở A. Ở code tác giả (E5) mức này là +5,8 / +7,4 / +4,3 / +4,4.

Kết luận:
* **Khởi tạo độc lập tự nó không thay đổi DDCL Ensemble.** Ở A mọi Δ của ô I nằm trong 0,0 đến +0,3 (p ≥ 0,68), ở B nằm trong −2,6 đến +1,2 (chỉ Haberman đạt p = 0,037 chưa hiệu chỉnh, theo hướng **giảm**, và không còn ý nghĩa sau hiệu chỉnh Holm).
* **Validation split riêng của từng thành viên mới là yếu tố tạo ra khác biệt, và chỉ dưới giao thức A.** Mỗi mạng thấy một 80% khác của file train nên phủ ghi nhớ nhiều hàng test hơn (§2.4). Ở A, Pima V (p = 0,0017) còn ý nghĩa sau Holm cho 23 phép so sánh (p hiệu chỉnh 0,040); Pima IV, Liver IV và Liver V có p chưa hiệu chỉnh 0,004 đến 0,010 nhưng p hiệu chỉnh 0,09 đến 0,19. Hướng của tác động nhất quán ở cả 4 tập.
* **Ở train tách rời (B), không yếu tố nào tạo ra khác biệt đáng kể** (|Δ| ≤ 2,6; ensemble hơn thành viên trung bình tối đa +1,5), nên cả khởi tạo lẫn split độc lập đều không giúp ensemble khi test thực sự mới.
* Vì vậy cách giải thích "6 mạng cùng khởi tạo nên nhóm thấp hơn paper" **không đứng vững**. Khởi tạo độc lập không làm accuracy của nhóm gần mức paper. Phần đóng góp thực của khác biệt cách khởi tạo và chia val là phần mà ở B không xuất hiện.
* **Giới hạn:** 10 seed; tập test cố định; thí nghiệm dùng mạng (64, 32) của nhóm, còn mạng của tác giả lớn hơn và có thể nhạy với khởi tạo hơn. Đây chưa được kiểm.

---

## 4. Giải thích từng khác biệt trên slide "So Sánh Standard Ensemble Và DDCL Ensemble"

### 4.1 DDCL Ensemble: paper cao hơn nhóm 4–29 điểm
Nguyên nhân chính là G1 + G3. Số của paper ≈ $f\cdot 1 + (1-f)\cdot$ (tổng quát hóa), với $f \approx 0.9$ ở file và khoảng 0.98 sau bỏ phiếu 6 mạng. Mức chênh lớn nhất ở những tập mà tổng quát hóa thấp (Haberman, Liver: tổng quát hóa khoảng 0.65–0.75, nên phần ghi nhớ thêm vào nhiều nhất). Mức chênh nhỏ nhất ở những tập vốn dễ (New-Thyroid, Cancer: tổng quát hóa đã khoảng 0.95). Pima chênh ít hơn Haberman/Liver vì $f$ thấp nhất (83% ở file, 67% mỗi mạng).

### 4.2 Standard Ensemble: paper cao hơn nhóm 0.6–18 điểm
Cùng nguyên nhân, nhưng yếu hơn, vì chỉ thành viên NN ghi nhớ, còn SVM (C = 1) thì không (§2.5). E3 cho thấy giao thức A, với NN và SVM hoạt động đúng, cho 90.0 / 87.4 / 83.2 / 95.5, gần với 90.3 / 85.3 / 87.0 / 95.5 của paper.

### 4.3 Hai lỗi của code phát hành khiến Standard Ensemble chạy lại thấp hơn paper (chỉ ảnh hưởng lần chạy lại)
1. **SVM nhiều lớp:** `experiments_svm` chuẩn hóa MinMax **cả cột `class`** rồi ép `int8` (`curriculum_lib.py:325–327`). Với 3 lớp {0, 1, 2}, nhãn thành {0, 0.5, 1} rồi {0, 0, 1}: lớp 1 bị gộp vào lớp 0, và "1" của SVM nghĩa là lớp 2. Ensemble lại so dự đoán này với nhãn thật lấy từ NN. Kết quả: Standard New-Thyroid = 68.18% ở mọi seed.
2. **NN NoCL học dữ liệu xếp theo khối lớp, không xáo** (H5/NN3 ở [18](18_RESULT_GAP_ANALYSIS.md)): mạng NoCL của New-Thyroid không bao giờ dự đoán lớp 2 (73.6%), và ở Haberman yếu hơn các thành viên khác (84.2% so với 89–93% ở A). Dù đã sửa nhãn SVM, Standard New-Thyroid vẫn chỉ 73.6%.

Hai lỗi này cho thấy số Standard Ensemble của paper ở New-Thyroid (95.45%) **không** sinh ra từ đúng phiên bản code đang phát hành. Có thể tác giả dùng một bản code khác, hoặc chọn một `training_strategy` khác cho NN. Nhóm không xác định được. Mục này còn mở.

### 4.4 Thứ tự: paper DDCL ≥ Std ở mọi tập, nhóm Std > DDCL ở 4/6 tập
* Paper: hệ quả tất yếu của giao thức A (§2.4, §2.5). Ở E2, P(DDCL ≥ Std) = 1.00 ở cả 4 tập.
* Nhóm: không có hiệu ứng ghi nhớ. Luật hòa theo prior thiên về lớp đa số, và các thành viên DDCL có cùng khởi tạo (§2.6). Khi giữ nguyên code tác giả nhưng tách đúng (B), thứ tự cũng không ổn định (P = 0.6–0.8 ở Liver, Pima).
* Vì paper chỉ có một lần chạy cho mỗi ô, thứ tự trong paper vốn cũng không kiểm định được.

### 4.5 σ = 0 ở paper, 1.8–6.8 ở nhóm
NN6 (§2.7). Thêm một chi tiết: do test của paper có $f \approx 0.9$, ngay cả khi huấn luyện lại thì σ dưới A cũng chỉ 1.2–2.8 điểm, vì phần đã học gần như luôn đúng. Ở nhóm, σ phản ánh nhiễu nhị thức của một tập test nhỏ và tách rời ($\sqrt{p(1-p)/n} \approx 8$ điểm với Haberman, n = 31).

### 4.6 Ensemble của paper cao hơn mô hình đơn lẻ (Table 1) tới 28 điểm, của nhóm thì xấp xỉ
Table 1 dùng giao thức khác: chia ngẫu nhiên tách rời (`training_df.sample(frac=0.1)`, test không nằm trong train), 200 epoch. Table 3 dùng giao thức A, 600 epoch. Hai bảng của paper vì vậy cũng đo hai đại lượng khác nhau. Phần "ensemble tốt hơn" chủ yếu là chênh lệch giao thức, không phải lợi ích của việc tổ hợp.

---

## 5. Giới hạn và điều chưa giải thích được

1. **Breast Cancer (D) và Cancer:** chỉ có bằng chứng mô phỏng (E4). Repo không có file ensemble cho hai tập này.
2. **Standard Ensemble New-Thyroid (95.45%)** không sinh ra được từ code phát hành (§4.3). Giao thức A với mô hình hoạt động đúng (E3) thì cho đúng 95.45%.
3. **Pima DDCL:** số paper (88.31) thấp hơn mọi lần chạy A của nhóm (89.6–94.8). Có thể do phiên bản TF/Keras khác hoặc chỉ là một lần rút. Kết luận về giao thức không đổi, vì B chỉ đạt 67.5–74.0.
4. E2 dùng 10 seed cho mỗi điều kiện (paper không có phân phối để so). Các khoảng [min, max] chỉ để định vị số của paper, không phải khoảng tin cậy.
5. Cơ chế "rút độc lập" (G2) là suy luận phù hợp nhất với dữ liệu. Nhóm không có kịch bản tạo file của tác giả để xác nhận trực tiếp.

---

## 6. Hệ quả cho báo cáo của nhóm

* Không nên trình bày Table 3 như "nhóm thất bại khi tái lập ensemble". Nhóm đã tái lập được: cùng code, cùng file thì ra cùng mức (E2-A). Và nhóm đã chỉ ra đại lượng đó đo gì (E2-B, E3).
* Có thể cập nhật slide NN6 với một dòng bằng chứng: "Tập test Table 3 có 83–100% hàng nằm trong file train; dùng train tách đúng (cùng kích thước, cùng test) thì code tác giả cho 78 / 64 / 70 / 95%, bằng mức của nhóm" kèm hình [`fig_ensemble_gap.png`](../outputs/ensemble_gap/fig_ensemble_gap.png).
* Kết luận của paper "DDCL Ensemble cải thiện 1–11% so với Standard Ensemble" chỉ đúng dưới giao thức A. Dưới giao thức tách rời (B, nhóm), thứ tự này không ổn định.

---

## 7. Tái lập

```bash
# từ thư mục ML/
ML_Project_DDDCL/.venv/Scripts/python.exe ML_Project_DDDCL/tools/experiment/ensemble_test_overlap_audit.py      # vài giây
(cd ML_Project_DDDCL && bash tools/experiment/run_author_code_ensemble_all.sh)                                            # ~1 giờ, 10 tiến trình song song (môi trường .venv-author-tf)
ML_Project_DDDCL/.venv/Scripts/python.exe ML_Project_DDDCL/tools/experiment/group_model_author_protocols.py  # ~30 phút
ML_Project_DDDCL/.venv/Scripts/python.exe ML_Project_DDDCL/tools/experiment/ensemble_file_construction_sim.py   # ~1 phút
ML_Project_DDDCL/.venv/Scripts/python.exe ML_Project_DDDCL/tools/analysis/author_code_ensemble_analyze.py            # tổng hợp, bảng, hình
```
Trên Windows, đặt `PYTHONIOENCODING=utf-8` để in được tiếng Việt ra console.
