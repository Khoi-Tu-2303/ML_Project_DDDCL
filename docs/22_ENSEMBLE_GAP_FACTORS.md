# Vì sao ensemble của nhóm thấp hơn paper: các yếu tố và mức đóng góp

Tài liệu tóm tắt kết luận của [21_ENSEMBLE_GAP.md](21_ENSEMBLE_GAP.md) (báo cáo đầy đủ, có lý thuyết và 8 thí nghiệm). Đọc tài liệu này trước; tra 21 khi cần chi tiết.

Ngày lập: 2026-11-20. Số liệu: [`outputs/ensemble_gap/`](../outputs/ensemble_gap/). Script chạy: [`tools/experiment/`](../tools/experiment/); tổng hợp: [`tools/analysis/`](../tools/analysis/).

---

## 1. Kết luận

Khoảng cách ở Table 3 (Standard Ensemble và DDCL Ensemble) giữa paper và nhóm đến từ **cách đánh giá**, không đến từ chất lượng mô hình hay từ khởi tạo:

| # | Yếu tố | Kết luận | Mức đóng góp (DDCL Ensemble) |
|---|---|---|---|
| 1 | **Tập đánh giá nằm trong dữ liệu huấn luyện.** Trong bản phát hành của tác giả, tập test của Table 3 không tách rời file train ensemble: 68–81% hàng test mà mạng nhận được khi học đã có giá trị trùng với hàng test | **Nguyên nhân chính** | +4,1 đến +27,4 điểm (đổi file train từ "tách rời" sang file của tác giả, cùng tập test) |
| 2 | **Mỗi thành viên có validation split ngẫu nhiên riêng** (code tác giả không đặt seed). Mỗi mạng thấy một 80% khác của file train nên phủ được nhiều hàng test đã có trong train hơn | **Khuếch đại yếu tố 1**, chỉ khi có yếu tố 1 | +0,9 đến +5,3 điểm ở giao thức của tác giả; −1,3 đến +1,9 (không có ý nghĩa) khi train tách rời |
| 3 | **Khởi tạo trọng số ngẫu nhiên độc lập giữa các thành viên** | **Không phải nguyên nhân** | +0,07 điểm ở giao thức của tác giả, −0,21 ở train tách rời (không có ý nghĩa) |
| 4 | Luật hòa phiếu và SVM của Standard Ensemble | Nguyên nhân phụ, chỉ với Standard | Liver: 87,1% (hòa theo nhãn nhỏ nhất) so với 67,1% (hòa theo prior), cùng dự đoán |
| 5 | Kiến trúc mạng tinh chỉnh theo từng tập của tác giả | Có thể giải thích khoảng thiếu còn lại ở Liver, **chưa kiểm** | Liver DDCL còn thiếu 1,2 điểm sau yếu tố 1 và 2 |
| 6 | Paper báo một lần chạy, σ = 0,000 | Số của paper là một mẫu duy nhất | |

**Cách phát biểu chính xác.** Ensemble của nhóm thấp hơn paper vì (a) tập test của paper không tách rời tập train, và (b) trên tập test đó, việc mỗi thành viên có validation split riêng làm ensemble nhớ được nhiều hàng test hơn. Khởi tạo ngẫu nhiên độc lập không đóng góp. Khi đọc đúng hai file của tác giả, pipeline của nhóm cho kết quả gần mức paper.

> **Lưu ý về từ "tập đánh giá".** Vấn đề không phải là tập test "dễ hơn" hay dữ liệu có bản sao. Chồng lấn là hàng **vật lý dùng chung** giữa test file và train file, không phải bản sao vốn có của benchmark: chặn dưới số hàng dùng chung là 29/31, 31/34, 64/77, 22/22, và đối chứng (chế độ đơn lẻ của chính tác giả, chia theo chỉ số) chỉ có 0 đến 1,8 hàng trùng. Bản sao vốn có vẫn là đặc tính của bộ dữ liệu và được giữ nguyên trong mọi thí nghiệm.

---

## 2. Phân rã khoảng cách paper − nhóm (DDCL Ensemble)

Cùng pipeline của nhóm (6 chiến lược, MLP (64, 32), 600 epoch), đổi từng bước:

| Bước | Thay đổi | Haberman | Liver | Pima | New-Thyroid |
|---|---|---|---|---|---|
| G | Hiện tại: chia phân tầng 70/20/10, 30 seed | 69,25 | 68,10 | 71,08 | 95,76 |
| B | Tập test cố định của tác giả, train tách rời | 79,03 | 63,24 | 66,62 | 95,00 |
| A | Train = file train ensemble của tác giả | 95,81 | 90,59 | 88,18 | 99,09 |
| IV | + mỗi thành viên có split và khởi tạo riêng (như tác giả) | 97,74 | 95,88 | 91,82 | 100,00 |
| Paper | Một lần chạy | 96,77 | 97,06 | 88,31 | 100,00 |

Đóng góp của từng bước (điểm):

| Bước | Haberman | Liver | Pima | New-Thyroid |
|---|---|---|---|---|
| G → B: đổi sang tập test cố định và train tách rời | +9,8 | −4,9 | −4,5 | −0,8 |
| **B → A: file train chứa các hàng test (yếu tố 1)** | **+16,8** | **+27,4** | **+21,6** | **+4,1** |
| A → IV: split và khởi tạo riêng cho từng thành viên (yếu tố 2 và 3) | +1,9 | +5,3 | +3,6 | +0,9 |
| IV → paper: phần còn lại | −1,0 | +1,2 | −3,5 | 0,0 |
| **Tổng khoảng cách paper − G** | **27,5** | **29,0** | **17,2** | **4,2** |

Ghi chú:
* **B → A là bước lớn nhất ở cả 4 tập** (so với G → B, bước này ở Liver và Pima còn đi ngược chiều).
* **G → B** không phải so sánh có kiểm soát: nó đổi cả tập test (một mẫu cố định 22 đến 77 hàng, sai số chuẩn khoảng 8 điểm ở Haberman) lẫn cách chia. Không nên đọc bước này như một hiệu ứng riêng.
* **IV → paper** gồm cả kiến trúc, phiên bản thư viện và nhiễu của một lần chạy duy nhất.
* Số của paper cách điều kiện IV tối đa 3,5 điểm ở cả 4 tập (Pima là tập xa nhất; điều kiện A của Pima, 88,18, lại sát paper hơn).

Standard Ensemble (NN + SVM), cùng các bước:

| | Haberman | Liver | Pima | New-Thyroid |
|---|---|---|---|---|
| G | 74,73 | 67,43 | 72,77 | 94,85 |
| B | 79,03 | 57,94 | 70,65 | 95,00 |
| A | 87,42 | 70,29 | 83,25 | 95,45 |
| Paper | 90,32 | 85,29 | 87,01 | 95,46 |

Standard bị ảnh hưởng yếu hơn DDCL vì SVM (C = 1) không ghi nhớ tập học. Khoảng thiếu còn lại ở Liver (15,0 điểm) khớp với yếu tố 4: ở code tác giả, cùng dự đoán nhưng luật hòa theo nhãn nhỏ nhất cho 87,1, còn hòa theo prior (luật của nhóm) cho 67,1. Điểm này đo ở E5 trên code tác giả, chưa chạy lại riêng trên pipeline nhóm.

---

## 3. Bằng chứng cho từng yếu tố

**Yếu tố 1: tập test nằm trong train** (E1, E2, E6, E7).
* Tập test cố định (`ensemble/<tập>_test.csv`, 31 / 34 / 77 / 22 hàng) bị đọc qua `curriculum_lib.py:241–242`; không có đoạn nào kiểm tra hay loại các hàng này khỏi file train.
* Chặn dưới số hàng vật lý dùng chung giữa hai file là 29 / 31 / 64 / 22. Một phép chia rời nhau cho 0.
* Chạy nguyên văn code tác giả (E2): file của tác giả cho DDCL 96,1 / 96,5 / 92,2 / 99,6 (số của paper nằm trong khoảng chạy của 3/4 tập); phần bù đúng cho 78,4 / 64,1 / 70,0 / 95,5, tức mức của nhóm.
* Pipeline của nhóm (E7): cùng quy luật, với mức giảm A → B là 16,8 / 27,4 / 21,6 / 4,1 điểm.
* Phân rã accuracy: accuracy test ≈ f × (accuracy trên hàng đã học, gần 1) + (1 − f) × (tổng quát hóa). Dự báo lệch quan sát tối đa 1,4 điểm (E5).

**Yếu tố 2 và 3: split riêng so với khởi tạo riêng** (E8, 240 lượt ensemble, mỗi lần đổi một yếu tố).

| DDCL Ensemble, Δ so với cách nhóm đang làm | Giao thức A | Giao thức B |
|---|---|---|
| Khởi tạo độc lập | +0,07 (p ≥ 0,68 ở cả 4 tập) | −0,21 |
| Split độc lập | +2,9 (cả 4 tập cùng chiều; Pima còn ý nghĩa sau hiệu chỉnh Holm) | −0,10 |
| Cả hai | +2,9 | +0,50 |

Bất đồng giữa thành viên ở A: khởi tạo độc lập 0,019 → 0,030; split độc lập → khoảng 0,085. Mạng 600 epoch gần như nhớ hết tập học, nên lỗi của nó do hàng nào nằm trong tập học quyết định, ít do khởi tạo.

**Yếu tố 4: luật hòa và SVM.** Trên New-Thyroid, SVM trong code tác giả chuẩn hóa cả cột nhãn rồi ép `int8` (`curriculum_lib.py:325–327`), nên lớp 1 bị gộp vào lớp 0 và Standard ra 68,2% ở mọi seed. Phần này chỉ ảnh hưởng lần chạy lại code tác giả. Số 95,45% của paper không sinh ra được từ code phát hành.

---

## 4. Giới hạn và điều chưa kiểm

1. **Cách tạo file ensemble là suy luận.** Repo không có script tạo file. Khớp phân phối siêu bội cho thấy train và test như hai lần rút độc lập (p = 0,07 đến 1,0), nhưng khớp không chứng minh được. Cách xác nhận trực tiếp là hỏi nhóm tác giả hoặc mở issue trên repo.
2. **Đường chạy `load_and_predict` chưa được chạy nguyên bản.** Kết luận "σ = 0 vì nạp lại cùng trọng số" dựa trên đọc code (`curriculum_lib.py:303, 313`, `distribution.py:67`). E2 lấy dự đoán ở epoch 600 trong bộ nhớ và tự viết lại luật bỏ phiếu. Có thể kiểm bằng cách chạy `train_and_save` rồi `load_and_predict` với 30 lần.
3. **E2 ước lượng hơi cao số hàng test "đã học"** ở NO_CL, CL-Density và CL-Point vì `drop_remainder=True` làm rơi n mod 32 hàng cuối của `training_df` (E6). Kết luận so sánh A với B không đổi.
4. **Breast Cancer (D) và Cancer:** repo không có file ensemble; kết luận chỉ dựa trên mô phỏng (E4). Banknote không có trong Table 3.
5. **Kiến trúc:** thí nghiệm dùng mạng (64, 32) của nhóm. Mạng của tác giả lớn hơn và có thể nhạy với khởi tạo hơn.
6. **Quy mô:** mỗi ô E7 và E8 có 10 seed, tập test cố định; các khoảng [min, max] chỉ để định vị số của paper, không phải khoảng tin cậy.

---

## 5. Hệ quả cho báo cáo và slide

* Không nên viết "nhóm không tái lập được Table 3". Nhóm đã tái lập được mức của paper bằng cách đọc đúng hai file của tác giả, và chỉ ra được vì sao mức đó không phải khả năng tổng quát hóa.
* Số trung thực về tổng quát hóa là G hoặc B. Nếu đưa số A vào báo cáo, ghi rõ 68–81% hàng test đã có trong train.
* Không nên trình bày khởi tạo ngẫu nhiên như một lý do. Với mạng của nhóm, thí nghiệm E8 không cho thấy tác động.
* Phát biểu về tác giả nên dùng dạng mô tả: "trong bản phát hành, tập test của Table 3 không tách rời file train ensemble", không viết "tác giả chia sai". Mục 4.1 là điều chưa xác nhận.
* Kết luận của paper "DDCL Ensemble cải thiện 1–11% so với Standard Ensemble" chỉ lặp lại được dưới giao thức A (10/10 seed). Dưới train tách rời thứ tự này không ổn định.

---

## 6. Tái lập

```bash
# từ thư mục ML/ (E1 đến E5, E6) và ML/ML_Project_DDDCL (E7, E8)
bash tools/experiment/run_author_code_ensemble_all.sh   # E2: code tác giả, ~1 giờ (.venv-author-tf)
bash tools/experiment/run_group_pipeline_on_author_files_all.sh                    # E7: pipeline nhóm trên file tác giả, ~25 phút
bash tools/experiment/run_ensemble_member_independence_all.sh                    # E8: khởi tạo và split độc lập, ~40 phút
```
Chi tiết từng thí nghiệm và danh mục file kết quả: [21_ENSEMBLE_GAP.md](21_ENSEMBLE_GAP.md), [outputs/ensemble_gap/README.md](../outputs/ensemble_gap/README.md).
