# SMOTE trong code của tác giả (NN5)

Tài liệu nối tiếp [16_OVERSAMPLE_VS_PAPER.md](16_OVERSAMPLE_VS_PAPER.md) §2 (paper mô tả gì) và [18_RESULT_GAP_ANALYSIS.md](18_RESULT_GAP_ANALYSIS.md) §3.7 (SMOTE ảnh hưởng accuracy ra sao). Ở đây chỉ mô tả **code tác giả làm gì**, đã chạy `DDCL/dataset.py` nguyên văn trên dữ liệu thật để lấy số. Slide: NN5a, NN5b, NN5c, NN5d trong [`05_analysis.tex`](../../Dynamic_DDCL_Reproduction/sections/05_analysis.tex).

## 1. Tóm tắt

| Câu hỏi | Paper (Static, Algorithm 1) | Code tác giả (`dataset.py`) |
|---|---|---|
| SMOTE chạy trên đơn vị nào? | quantile `q` của từng lớp | **bin đã gộp các lớp** (cùng chỉ số quantile của mọi lớp), `divide_by_quantile`, dòng 250–296 |
| Bin nào được chạy? | `\|q\| < 3` | bỏ bin có tổng ≤ 3 mẫu (kể cả bin rỗng), lấy **một nửa** số bin còn lại có tổng mẫu **nhỏ nhất** (`int(0.5·n_bin)`, dòng 217–219), rồi chỉ bin có **mọi lớp > 3 mẫu** (`KNN_VALUE = 3`, dòng 274) |
| Sinh bao nhiêu mẫu? | không nói | `SMOTE(sampling_strategy='minority', k_neighbors=3)`: lớp ít mẫu nhất của bin được nâng lên bằng lớp đông nhất (dòng 278); không có `random_state` |
| Mẫu tổng hợp nằm ở đâu? | không nói | nối vào **cuối bin** (`pd.concat([data_resampled, label_resampled])`, dòng 281); sau đó bin được sắp (Density) hoặc `sort_index()` (Point) như NN3b, NN3c |
| Chạy khi nào? | không nói | trong `prepare_curriculum`, **trước** khi `experiments_neural_network` chia validation / test (`curriculum_lib.py:238–247`) |
| Chiến lược nào? | `distribution.py:36` | Density, Point, SP-Density, SP-Point (bật cứng, không phải tuỳ chọn) |

Hai chi tiết cài đặt kiểm bằng cách chạy:

1. `imblearn` ép giá trị nội suy về kiểu của cột, nên **cột nguyên bị cắt về số nguyên** (Haberman, Cancer và nhiều cột của Pima là cột nguyên).
2. SMOTE nhận cả hai cột phụ `dist_centroid` và `rank` làm đặc trưng; hai cột này chỉ bị bỏ ở `dataset.py:294`, sau khi sinh mẫu.

Code nhóm (`src/dddcl/curriculum/resample.py`, `within_bin_minority_v1`) khác ở: xét mọi bin (không lọc nửa nhỏ nhất), mặc định `sampling_strategy='auto'`, có `random_state` theo seed, chạy trên train sau khi chia, mẫu tổng hợp có ID riêng. Phiên bản này tắt trong mọi kết quả chính thức.

## 2. Số liệu thật (S1)

"Bin xét" = bin có tổng > 3 mẫu; "chạy" = nằm trong nửa nhỏ nhất của các bin xét và mọi lớp > 3 mẫu.

| Tập | Số dòng | Số bin xét | Bin chạy SMOTE | Mẫu tổng hợp thêm | % pool |
|---|---|---|---|---|---|
| Pima | 768 | 10 | 2, 5, 8, 9 (bin 10 cũng thuộc nửa nhỏ nhất nhưng lớp 1 chỉ có 3 mẫu) | 13 + 13 + 24 + 9 = **59** | 7.1% |
| Cancer | 457 | 11 | 2, 9, 10 | **15** | 3.2% |
| Haberman | 306 | 7 | 3 | **1** | 0.3% |
| Liver | 345 | 9 | 3 (6 / 6, không thêm), 8 | **1** | 0.3% |
| New-Thyroid | 215 | 9 | không bin nào | **0** | 0% |

Chi tiết từng bin: [`outputs/smote_illustration/s1_author_smote_trace.md`](../outputs/smote_illustration/s1_author_smote_trace.md). Số mẫu thêm không đổi giữa 20 lần chạy (SMOTE chỉ ngẫu nhiên ở **vị trí** mẫu, không ở **số** mẫu). Con số 59 / 827 của Pima khớp với E5 ở doc 18 §3.7.

## 3. Mẫu tổng hợp sau chia (S2)

Chạy 30 lần toàn bộ SMOTE rồi chia như `curriculum_lib.py:238–247` (validation = 20% pool, test = 10% phần còn lại). Với mỗi mẫu tổng hợp, khôi phục hai mẫu gốc bằng cách giải `s = a + u(b − a)` (có cắt nguyên); **khôi phục được 100%**.

| Tập | % dòng test là tổng hợp | Trong đó, % có cả 2 mẫu gốc ở train | % mẫu tổng hợp ở train có ≥ 1 mẫu gốc ở test |
|---|---|---|---|
| Pima | 7.3% | 51% | 15% |
| Cancer | 2.9% | 64% | 14% |
| Haberman, Liver | 0.4–0.5% (1 mẫu tổng hợp, không đủ để ước lượng) | | |

Cách đọc: một mẫu test tổng hợp là một điểm trên đoạn nối hai mẫu cùng lớp; khi cả hai nằm trong train thì mạng đã thấy hai đầu đoạn. Ngược chiều, một mẫu tổng hợp trong train có thể được nội suy từ một mẫu thật nằm ở test, nên thông tin của mẫu test nằm trong train. Chế độ ensemble (Table 3) đọc test từ file riêng, nên ở đó mẫu tổng hợp chỉ vào train và validation.

Mức ảnh hưởng lên accuracy (Pima +1.48 điểm đến từ mẫu tổng hợp trong test, 92.8% đúng so với khoảng 70% ở mẫu thật) đã có ở doc 18 §3.7; tài liệu này không lặp lại.

## 4. Giới hạn

- Mô tả dựa trên `DDCL` commit c72c344. Số liệu của paper có thể sinh bằng phiên bản khác (doc 18 §3.8).
- S2 mô phỏng **chế độ một mô hình**. Chế độ ensemble không đưa mẫu tổng hợp vào test, nên con số "% dòng test là tổng hợp" chỉ áp dụng cho Table 1, 2.
- Haberman, Liver, New-Thyroid gần như không có mẫu tổng hợp, nên NN5 không giải thích được chênh lệch ở ba tập này (khớp với doc 18).
- Hình NN5b, NN5c dùng dữ liệu giả định (một bin 5 + 7 mẫu); chỉ các số trong bảng ở trên là số đo.

## 5. Tái lập

```bash
# Môi trường TF của tác giả; chạy từ ML_Project_DDDCL
../.venv-author-tf/Scripts/python.exe tools/smote_illustration/s1_author_smote_trace.py      # §2
../.venv-author-tf/Scripts/python.exe -W ignore tools/smote_illustration/s2_parents_and_split.py   # §3
../.venv-author-tf/Scripts/python.exe tools/smote_illustration/s3_toy_example.py             # ví dụ hình NN5b
bash tools/smote_illustration/splice_nn5.sh        # sinh TikZ và chèn NN5a-c vào 05_analysis.tex
```

| File | Nội dung |
|---|---|
| `outputs/smote_illustration/s1_author_smote_trace.csv/.md` | đếm bin, chọn bin, số mẫu thêm (5 tập) |
| `outputs/smote_illustration/s2_parents_and_split.csv/.md` | vị trí mẫu tổng hợp sau chia, khôi phục cha mẹ |
| `outputs/smote_illustration/s3_toy_example.md` | toạ độ, láng giềng, hệ số `u` của ví dụ trong hình |
| `outputs/smote_illustration/nn5_frames.tex` | TikZ đã sinh cho NN5a–c |
