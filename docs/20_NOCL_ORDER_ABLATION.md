# Baseline No Curriculum của tác giả có thật sự bất lợi không? Kiểm chứng bằng thí nghiệm đổi một yếu tố

Tài liệu nối tiếp [18_RESULT_GAP_ANALYSIS.md](18_RESULT_GAP_ANALYSIS.md) §3.5 (H5) và [19_R1_COMPARISON.md](19_R1_COMPARISON.md) §3.1 hàng 1. Ngày lập: 2026-11-20.

## 0. Câu hỏi và kết luận ngắn

Nhận định cần kiểm chứng (19_R1_COMPARISON §3.1, hàng 1):

> Thứ tự dữ liệu của No Curriculum và Self-Paced: code tác giả `groupby(class)` rồi nối, xếp liền theo lớp, không xáo; nhóm dùng hoán vị ngẫu nhiên. Bằng chứng: độ thuần lớp trong batch 0.90–0.99 (xáo i.i.d.: 0.58–0.74); loss train cuối của No Curriculum cao nhất (Haberman 0.320 so với 0.198–0.267). Hệ quả: baseline No Curriculum của tác giả bất lợi.

Trước tài liệu này, bằng chứng của H5 chỉ là (a) đo độ thuần lớp của batch, (b) so loss giữa các chiến lược trong lần chạy lại code tác giả, và (c) so với pipeline của nhóm. Chưa có thí nghiệm nào chỉ đổi thứ tự dữ liệu trên chính code tác giả. Mục (b) bị lẫn nhiều yếu tố: các nhánh khác nhau còn khác ở SMOTE, thứ tự theo quantile, việc có xáo hay không, và việc có bỏ đuôi hay không.

| Phần của nhận định | Kết luận sau thí nghiệm | Mức bằng chứng |
|---|---|---|
| NoCL của tác giả được nạp theo thứ tự xếp lớp, không xáo | **Đúng** | Đọc code + đo trực tiếp (§1, §3.1) |
| **Self-Paced** cũng bị như vậy | **Sai.** `fit` với mảng NumPy xáo lại mỗi epoch | Đọc mã Keras + loss (§1, §2) |
| Batch gần như một lớp | **Đúng.** Độ thuần 0.91–0.99 so với 0.59–0.74 khi xáo | Đo trong chính thí nghiệm E9 (§3.1) |
| Vì vậy loss train của NoCL cao hơn | **Đúng rõ ở 3/7 tập** (Haberman, Pima, Clean1), có xu hướng ở Liver (không có ý nghĩa); **ngược chiều** ở New-Thyroid; ≈0 ở Cancer, Banknote | E9, ghép cặp theo seed (§3.2) |
| Vì vậy accuracy của NoCL thấp hơn ("bất lợi") | **Không chứng minh được** ở 6/7 tập; chỉ có tác động lớn ở New-Thyroid và nguyên nhân là việc **bỏ đuôi**, không phải thứ tự | E9 (§3.3) |
| "Loss cao nhất ở mọi tập" (18 §3.5) | **Sai.** Chỉ Haberman, Pima, Clean1 | Tính lại từ `author_rerun` (§2) |

Ý chính: cơ chế "batch một lớp" **có thật và làm loss huấn luyện cao hơn**, nhưng không biến thành accuracy thấp hơn có thể phát hiện được trên các tập nhị phân với test nhỏ. Phần bất lợi về accuracy đo được duy nhất đến từ `drop_remainder=True` (bỏ đuôi), và chỉ ở New-Thyroid.

---

## 1. Mã nguồn tác giả: ai được xáo, ai không

| Nhánh | Dữ liệu vào `fit` | Có xáo trong lúc train? | Bằng chứng |
|---|---|---|---|
| No Curriculum | `tf.data.Dataset` từ `pd.concat(all_data)` (xếp theo lớp), `.batch(32, drop_remainder=True)` | **Không** | `distribution.py:80`, `curriculum_lib.py:52-59, 255-258`; adapter `tf.data` của Keras không có tham số xáo (`tf_dataset_adapter.py`) |
| Self-Paced | `pd.concat(all_data)` (cũng xếp theo lớp), nhưng đổi sang mảng NumPy rồi `model.fit(x, y, batch_size=32, ...)` | **Có**: `shuffle=True` mặc định, hoán vị lại mỗi epoch | `curriculum_lib.py:263-272, 123`; `array_data_adapter.py:129-132` (`tf.random.shuffle(indices)`) |
| Density, Point | `prepare_curriculum(...)`: ghép theo quantile, nạp bằng `tf.data` không xáo | Không, nhưng mỗi quantile chứa nhiều lớp nên batch trộn hơn | `curriculum_lib.py:255-258` |
| SP-Density, SP-Point | thứ tự quantile, nhưng nạp qua mảng NumPy | Có (thứ tự curriculum bị xáo mất) | như Self-Paced; thí nghiệm E1 ở 18 §3.6 |

Hệ quả: câu "No Curriculum **và Self-Paced** xếp liền theo lớp, không xáo" chỉ đúng với NoCL. Self-Paced có pool xếp theo lớp, nhưng thứ tự đó bị `fit` xóa ngay trước khi huấn luyện.

## 2. Số liệu loss đã có, tính lại từ `outputs/author_rerun/`

Loss train epoch cuối, trung bình 30 lần chạy bằng code tác giả (đọc `history.loss[-1]` từ mỗi `run_*.json`):

| Tập | NoCL | Density | Point | Self-Paced | SP-Density | SP-Point |
|---|---|---|---|---|---|---|
| Haberman | **0.320** | 0.267 | 0.259 | 0.210 | 0.198 | 0.214 |
| Pima | **0.176** | 0.142 | 0.125 | 0.069 | 0.067 | 0.074 |
| Clean1 | **0.099** | 0.000 | 0.038 | 0.000 | 0.009 | 0.001 |
| Liver | 0.022 | 0.031 | 0.029 | 0.010 | 0.016 | 0.024 |
| New-Thyroid | 0.026 | 0.058 | 0.044 | 0.054 | 0.059 | 0.050 |
| Cancer | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 |
| Banknote | 0.003 | 0.003 | 0.003 | 0.002 | 0.003 | 0.003 |

- NoCL có loss cao nhất chỉ ở **3/7 tập** (Haberman, Pima, Clean1). Ở Liver, Density và Point cao hơn NoCL; ở New-Thyroid NoCL thấp nhất. Phát biểu "thấy ở mọi tập" trong 18 §3.5 cần bỏ.
- Self-Paced có loss cùng nhóm với SP-Density/SP-Point (Haberman 0.210 so với 0.198 và 0.214), cách xa NoCL (0.320). Điều này khớp với việc Self-Paced được xáo (§1), nên không thể xếp Self-Paced cùng NoCL.
- New-Thyroid: loss NoCL **thấp** vì mô hình không bao giờ thấy lớp 2 (§3.3). Loss thấp ở đây là dấu hiệu của bài toán dễ hơn bị bỏ sót, không phải huấn luyện tốt hơn.
- So sánh này vẫn **lẫn yếu tố** (SMOTE, quantile, bỏ đuôi), nên chỉ dùng như dấu hiệu, không dùng như bằng chứng nhân quả. Nhân quả được kiểm bằng E9.

---

## 3. Thí nghiệm E9: đổi riêng thứ tự và việc bỏ đuôi trên code tác giả

**Thiết kế.** Dùng nhánh No Curriculum của code tác giả (TF 2.17 / Keras 3.4.1), sao lại từng dòng `experiments_neural_network` (như E5, [`author_ablation.py`](../tools/gap_analysis/author_ablation.py)). Mỗi lần chạy dùng cùng seed, cùng cách chia train/val/test, cùng khởi tạo mô hình, cùng thống kê chuẩn hoá, rồi chạy 4 nhánh chỉ khác pipeline nạp dữ liệu. Kiến trúc và siêu tham số là của tác giả theo từng tập, 200 epoch.

| Nhánh | Thứ tự | Đuôi `n_train mod 32` | Vai trò |
|---|---|---|---|
| `verbatim` | xếp theo lớp, cố định | bỏ (luôn là lớp cuối) | code tác giả nguyên bản |
| `shuf_drop` | xáo mỗi epoch | bỏ (ngẫu nhiên mỗi epoch) | tác động của **thứ tự** |
| `sorted_keep` | xếp theo lớp | giữ hết | tác động của **bỏ đuôi** |
| `shuf_keep` | xáo mỗi epoch | giữ hết | cả hai |

- **Phạm vi:** 7 tập (Haberman, Pima, Liver, Cancer, New-Thyroid, Clean1, Banknote) × 30 seed × 4 nhánh = 840 lần huấn luyện. Chỉ chạy NoCL, không SMOTE.
- **Ghi lại:** accuracy test, recall từng lớp, loss train cuối, độ thuần lớp trung bình của các batch trong một epoch.
- **Thống kê:** hiệu theo seed so với `verbatim`; Wilcoxon ghép cặp; khoảng tin cậy bootstrap 95% (5000 lần) cho hiệu accuracy; tổng hợp qua tập bằng Wilcoxon trên 7 hiệu trung bình.
- **Mã và kết quả:** [`tools/gap_analysis/order_ablation.py`](../tools/gap_analysis/order_ablation.py), [`analyze_order_ablation.py`](../tools/gap_analysis/analyze_order_ablation.py); bảng đầy đủ [`outputs/gap_analysis/order_ablation_summary.txt`](../outputs/gap_analysis/order_ablation_summary.txt); từng lần chạy ở `outputs/gap_analysis/order_final/<tập>/run_XX.json`.

### 3.1 Độ thuần lớp của batch (đo trong chính E9)

| Tập | `verbatim` (xếp lớp) | Xáo mỗi epoch | Số mẫu bỏ mỗi epoch ở `verbatim` |
|---|---|---|---|
| Banknote | 0.991 | 0.585 | 28 |
| Cancer | 0.983 | 0.632 | 9 |
| Clean1 | 0.986 | 0.591 | 23 |
| Haberman | 0.973 | 0.735 | 29 |
| Liver | 0.963 | 0.594 | 24 |
| New-Thyroid | 0.906 | 0.703 | 27 |
| Pima | 0.985 | 0.657 | 9 |

Khớp với `batch_purity.py` (18 §3.5). Cơ chế "batch gần như một lớp" được xác nhận trên batch thực sự đi vào `fit`.

### 3.2 Loss train cuối (`shuf_drop` − `verbatim`; âm = xáo giúp giảm loss)

| Tập | `verbatim` | `shuf_drop` | Δ | p (Wilcoxon) |
|---|---|---|---|---|
| Haberman | 0.325 | 0.274 | −0.051 | <0.001 |
| Pima | 0.173 | 0.069 | −0.104 | <0.001 |
| Clean1 | 0.021 | 0.006 | −0.016 | <0.001 |
| Liver | 0.038 | 0.023 | −0.015 | 0.34 |
| Cancer | 0.000 | 0.000 | ≈ 0 | <0.001 (độ lớn không đáng kể) |
| Banknote | 0.003 | 0.003 | −0.001 | 0.052 |
| New-Thyroid | 0.031 | 0.068 | **+0.037** | <0.001 |

Loss giảm ở 6/7 tập (Wilcoxon qua tập p = 0.16). Ở Haberman, Pima, Clean1 mức giảm lớn và nhất quán, đây là cơ chế đúng như giả thuyết H5. New-Thyroid ngược chiều vì lý do ở §4.3.

### 3.3 Accuracy test (hiệu so với `verbatim`, điểm %, KTC 95% bootstrap)

| Tập | n_test | `verbatim` | `shuf_drop` (thứ tự) | `sorted_keep` (bỏ đuôi) | `shuf_keep` (cả hai) |
|---|---|---|---|---|---|
| Haberman | 24 | 69.86 | −1.94 [−5.0, +1.1] p=0.33 | +0.42 [−2.4, +3.3] p=0.99 | −3.75 [−7.1, −0.3] p=0.09 |
| Pima | 61 | 70.93 | −1.37 [−3.2, +0.5] p=0.19 | −0.33 [−1.6, +0.8] p=0.59 | −1.09 [−2.9, +0.6] p=0.29 |
| Liver | 28 | 66.55 | +1.90 [−0.6, +4.5] p=0.13 | +2.14 [−0.1, +4.5] p=0.11 | +2.86 [+0.4, +5.2] p=0.06 |
| Clean1 | 38 | 90.88 | +2.11 [+0.1, +4.7] p=0.13 | +1.58 [−0.4, +4.0] p=0.21 | +1.49 [−0.4, +3.9] p=0.36 |
| Cancer | 37 | 96.22 | +0.09 [0, +0.3] p=0.32 | 0.00 p=1.0 | +0.09 p=0.32 |
| Banknote | 110 | 99.91 | +0.06 [0, +0.2] p=0.16 | +0.03 p=0.32 | +0.06 p=0.16 |
| **New-Thyroid** | 17 | **83.33** | **+9.61 [+5.9, +13.3] p<0.001** | **+9.02 [+5.5, +12.9] p<0.001** | **+10.20 [+6.3, +14.5] p<0.001** |

Qua 7 tập (trung bình các hiệu theo tập): `shuf_drop` +1.49 (5/7 tập dương, p = 0.38); `sorted_keep` +1.84 (5/7, p = 0.11); `shuf_keep` +1.41 (5/7, p = 0.47). Không tổng hợp nào có ý nghĩa; riêng New-Thyroid kéo cả ba trung bình lên.

**New-Thyroid là trường hợp duy nhất có tác động rõ, và nó đến từ bỏ đuôi, không từ thứ tự.**

- Recall lớp 2 của `verbatim` là **0.00** (ở cả 30 lần). Với `shuf_drop` là **0.71**.
- `sorted_keep` (vẫn xếp theo lớp, chỉ không bỏ đuôi) đã đạt +9.02, gần bằng `shuf_drop` (+9.61). Vậy chỉ cần lớp 2 không bị cắt khỏi đuôi (hoặc đuôi được xáo đều) là đủ để mô hình học được lớp này. Thứ tự lớp tự nó gần như không đóng góp thêm.
- Đây trùng kết quả E6 ở 18 §3.5 (recall lớp 2 = 0.000) và cho thấy thêm phần đối chứng nhân quả: bỏ nguyên nhân thì accuracy hồi phục.
- Loss của `verbatim` thấp (0.031) so với các nhánh còn lại (0.056–0.069) vì mô hình không phải khớp lớp 2, đúng như §2.

**Ở sáu tập còn lại, không có bằng chứng accuracy thấp đi do thứ tự.** Dấu của Δ không thống nhất: Haberman và Pima **thấp hơn** khi xáo (−1.9, −1.4, không có ý nghĩa), Liver và Clean1 **cao hơn** (+1.9, +2.1, không có ý nghĩa). Với n_test từ 24 đến 61, độ lệch chuẩn lấy mẫu của accuracy một lần chạy cỡ 9–10 điểm ở Haberman và Liver (xem 18 §3.1), nên các khác biệt cỡ 2 điểm nằm trong nhiễu.

**Một quan sát phụ về bỏ đuôi.** Ở Haberman, `sorted_keep` có loss **cao hơn** `verbatim` (+0.063, p < 0.001) với accuracy gần như không đổi (+0.42). Một giải thích khả dĩ (chưa kiểm tra): 29 mẫu bị bỏ mỗi epoch là các mẫu cuối của lớp cuối, và việc không phải khớp chúng làm loss nhìn thấp hơn mà không đổi accuracy.

---

## 4. Đối chiếu với pipeline của nhóm (đã có sẵn, không phải E9)

Hai bộ chạy 30 seed ghép cặp theo seed, đều NoCL, kiến trúc (64, 32): `outputs/single_model/` (xáo) và `outputs/runs_final_class_blocks/` (xếp theo khối lớp, không bỏ đuôi). Δ = xếp khối lớp − xáo.

| Tập | Accuracy: xáo | Accuracy: khối lớp | Δ (p) | Loss train Δ |
|---|---|---|---|---|
| Haberman | 71.29 | 73.12 | +1.83 (0.015) | +0.083 |
| Pima | 71.73 | 73.46 | +1.73 (0.010) | +0.124 |
| Liver | 68.10 | 70.00 | +1.90 (0.037) | +0.138 |
| Cancer | 96.38 | 96.45 | +0.07 (0.85) | +0.001 |
| New-Thyroid | 95.61 | 95.15 | −0.45 (0.28) | +0.017 |
| Clean1 | 92.71 | 92.50 | −0.21 (0.45) | 0.000 |
| Banknote, BCD, Optical | không đổi | | ≈ 0 | ≈ 0 |
| **ISOLET** | 95.34 | 92.97 | **−2.36 (0.001)** | **+0.202** |

- Loss train cao hơn khi xếp theo khối lớp ở mọi tập có loss khác 0, nhất quán với E9.
- Accuracy ở Haberman, Pima, Liver **cao hơn** khi xếp theo khối lớp (+1.7 đến +1.9, p < 0.05, nhưng không qua hiệu chỉnh đa tập và n_test nhỏ). Điều này ngược với "bất lợi". Một cách đọc hợp lý là khối lớp làm huấn luyện kém hiệu quả hơn nên mạng ít khớp nhiễu hơn trên bài toán nhỏ, khó. Giả thuyết này **chưa được kiểm tra**; đây chỉ là quan sát.
- **ISOLET (26 lớp)** là tập duy nhất trong pipeline nhóm mà xếp theo khối lớp làm accuracy giảm rõ (−2.4 điểm). Code tác giả chạy NoCL trên ISOLET cho 92.59 ± 1.51 (8 lần, 18 §3.4), gần với 92.97 của khối lớp. Lưu ý: chưa có thí nghiệm xáo/không xáo trên chính code tác giả cho ISOLET (mỗi lần chạy khoảng 17 phút), nên sự trùng hợp này chưa phải nhân quả.

---

## 5. Hệ quả cho các kết luận trước

| Phát biểu cũ | Cần đổi thành |
|---|---|
| 19 §3.1 hàng 1: "Thứ tự dữ liệu của No Curriculum **và Self-Paced**: xếp liền theo lớp, không xáo" | Chỉ No Curriculum. Self-Paced có pool xếp theo lớp nhưng `fit` xáo lại mỗi epoch (§1) |
| 19 §3.1 hàng 1: "loss train cuối của No Curriculum cao nhất" | Cao nhất ở Haberman, Pima, Clean1; xác nhận nhân quả bằng E9 (§3.2) |
| 19 §3.1 hàng 1: "Baseline No Curriculum của tác giả bất lợi" | Bất lợi về **loss huấn luyện**; về accuracy chỉ có tác động đo được ở New-Thyroid và nguyên nhân là bỏ đuôi (E9), không phải thứ tự |
| 18 §3.5: "Tác động lên loss huấn luyện thì thấy ở mọi tập" | Trong E9, loss giảm khi xáo ở 6/7 tập nhưng chỉ rõ ở Haberman, Pima, Clean1; ngược chiều ở New-Thyroid; ≈0 ở Cancer, Banknote |
| 18 §3.5, "Bằng chứng 4" (dấu hiệu hệ thống 9/10 tập, Wilcoxon p = 0.006, NoCL của paper thấp tương đối) | Không còn được giải thích bằng thứ tự dữ liệu: E9 không cho thấy thứ tự làm accuracy NoCL thấp đi ở các tập nhị phân. Quy luật này vẫn đo được trong số liệu paper nhưng nguyên nhân chưa rõ (nhiễu, hai đợt chạy khác nhau theo H2, hoặc code khác bản công bố theo H8) |
| 18 §0, dòng H5: "Ủng hộ (cơ chế đo được + dấu hiệu hệ thống 9/10 tập)" | Ủng hộ một phần: cơ chế và tác động lên loss được xác nhận; tác động lên accuracy chỉ do bỏ đuôi ở New-Thyroid; dấu hiệu 9/10 tập chưa giải thích được |
| 18 §4: "Phần có hệ thống phù hợp với việc baseline NoCL của tác giả bị bất lợi (batch một lớp)" | Giữ ý "không cần đến thứ tự dễ → khó" (vẫn được ủng hộ), nhưng bỏ ý batch một lớp làm accuracy thấp |

Điều **không** thay đổi: việc NoCL của nhóm là hoán vị ngẫu nhiên là lựa chọn đúng, và việc chênh lệch giữa chiến lược trong Table 1, 2 nằm trong nhiễu (H1) vẫn là kết luận mạnh nhất.

## 6. Giới hạn

1. **Test nhỏ, lực kiểm định thấp.** n_test từ 17 đến 110. E9 phát hiện được tác động cỡ 5–10 điểm (như New-Thyroid), không đủ lực với 1–2 điểm. "Không có ý nghĩa" ở đây không có nghĩa là "không có tác động".
2. **Chỉ NoCL, 7 tập.** Chưa chạy ISOLET, Optical Digits, Breast Cancer (D) (nhiều lớp hoặc chạy lại lỗi theo H8). Chưa chạy nhánh Density/Point (khác ở cả SMOTE).
3. **Thống kê chuẩn hoá** lấy từ pipeline `verbatim` ở mọi nhánh, vì `Normalization.adapt` của Keras không nhận batch cuối lẻ. Đây là yếu tố được giữ cố định, nhưng nghĩa là nhánh `*_keep` dùng thống kê tính trên dữ liệu đã bỏ đuôi.
4. **Xáo bằng `tf.data.shuffle` với bộ đệm bằng cả tập** và `reshuffle_each_iteration=True`. Đây tương đương xáo toàn cục mỗi epoch, giống nhánh SPL (`fit` mặc định), không phải một cấu hình mà tác giả từng chạy cho NoCL.
5. **Kết quả của tác giả** chạy bằng môi trường Keras 3.4.1 (README ghi TF 2.17). Theo H8, số liệu trong paper có thể không đến từ chính môi trường này; E9 kiểm tra cơ chế của code công bố, không tái tạo số liệu paper.
6. KTC bootstrap dùng một bộ sinh số ngẫu nhiên chung cho mọi tập (`default_rng(0)`), nên biên của KTC có thể lệch vài phần mười điểm nếu đổi tập chạy trước; các kết luận không phụ thuộc vào đó.

## 7. Tái lập

```
# E9, mỗi tập một tiến trình (môi trường ../.venv-author-tf), ~35–45 s mỗi seed khi chạy 7 tập song song
../.venv-author-tf/Scripts/python.exe tools/gap_analysis/order_ablation.py outputs/gap_analysis/order_ablation_runs "Haberman" 30
#   (lặp cho: Pima Indians Diabetes, Liver Disorder, Cancer, New-Thyroid, Clean1, Banknote)
python tools/gap_analysis/analyze_order_ablation.py outputs/gap_analysis/order_final
```

Ghi chú về thư mục: lần chạy E9 đầu tiên ghi vào `outputs/gap_analysis/order_ablation_runs/_work/order_<tập>/outputs/gap_analysis/order_ablation_runs/<tập>/` do đường dẫn tương đối bị lệch sau `chdir` (đã sửa trong script bằng `resolve()`); các file kết quả được sao gọn sang `order_final/`. Loss ở §2 tính bằng:

```
python - <<'EOF'   # đọc outputs/author_rerun/<tập>/<chiến lược>/run_*.json -> history["loss"][-1]
```
