# Tổng hợp tham khảo học thuật & Đề xuất chốt Điểm mạnh / Hạn chế cho Final (M3 + Lab 2)

> **Mục đích:** Tài liệu tóm tắt ngắn gọn để cả nhóm đọc và thống nhất bộ **$\ge 3$ điểm mạnh**, **2 hạn chế lý thuyết chính đưa lên Poster A2** (kèm hạn chế bổ sung cho `README.md`), và **$\ge 2$ hướng phát triển tương lai** trước khi chia nhau chạy thí nghiệm Lab 2.
>
> **Bài báo đối tượng:** S. Chaudhry & A. Sharma, *"Dynamic Data Distribution-based Curriculum Learning"*, *Information Sciences*, vol. 702, Art. no. 121924, 2025 (mở rộng từ Static DDCL, *IEEE Access*, vol. 12, pp. 138429–138440, 2024).

---

## 1. Ràng buộc của môn học cho giai đoạn Final (M3 + Lab 2)

Theo `docs/references/course/analysis.md` và `docs/references/course/empirics.md`:

1. **Sản phẩm nộp:** Đúng **1 file `.pptx`, gồm 1 slide duy nhất khổ dọc A2 (Portrait A2)**, bảo vệ trực tiếp tại **Poster Workshop**.
2. **Mức sàn bắt buộc phần lý thuyết (M3):**
   - Ít nhất **3 điểm mạnh**, mỗi điểm phải có bằng chứng từ bài báo hoặc kết quả tái lập Lab 1 (không khen suông).
   - Ít nhất **2 hạn chế lý thuyết** của bản thân phương pháp (không tính bug lập trình của tác giả), phát biểu đủ rõ để thiết kế thí nghiệm kiểm chứng được.
   - Ít nhất **2 hướng phát triển tương lai**, mỗi hướng gắn trực tiếp giải quyết 1 hạn chế nêu trên.
3. **4 trục phê bình được yêu cầu soi xét:**
   - *Giả định ẩn (Hidden assumptions):* phân phối dữ liệu, tính độc lập/cấu trúc đặc trưng, yêu cầu có sẵn toàn bộ dữ liệu + nhãn lúc đầu, giả định tối ưu.
   - *Tính chặt chẽ của tuyên bố (Soundness of claims):* mệnh đề/kết luận có thật sự được bằng chứng thực nghiệm hỗ trợ hay không.
   - *Hình thức hóa & hàm mục tiêu (Formulation & objective):* thuật toán cài đặt có bị lệch khỏi ý định ban đầu hoặc rơi vào trường hợp suy biến hay không.
   - *Độ phức tạp & khả năng tổng quát hóa (Complexity & generality):* chi phí thực tế và giới hạn khi bước ra khỏi bộ benchmark nhỏ của bài.
4. **Quy tắc chọn lọc lên Poster A2:** Nếu nhóm chứng minh được **hơn 2 hạn chế**, chỉ chọn **2 hạn chế đắt giá nhất** (đủ cả lý thuyết + số liệu đo đạc + link W&B) đưa lên mặt Poster A2; các hạn chế còn lại ghi đầy đủ trong `README.md`.
5. **Tracking W&B:** Toàn bộ run Lab 2 đẩy lên **cùng project công khai `dynamic-ddcl`**, nhưng **gắn tag riêng** (ví dụ `empirical` hoặc `demonstration`) và đặt `run_suffix` riêng để tách bạch với Lab 1.

### Liên hệ với chủ đề lớn của môn học (Continual / Online / Lifelong Learning)
- Môn học **không bắt buộc** điểm mạnh/yếu phải kéo sang Continual hay Online Learning — bài báo nhóm mình đăng ký thuộc nhánh **Lifelong Learning $\rightarrow$ Curriculum Learning**, nên trọng tâm vẫn là **phê bình chính lý thuyết của Dynamic DDCL**.
- Tuy nhiên, có thể tận dụng bức tranh chủ đề lớn như một **điểm cộng về góc độ *Generality & Hidden Assumptions***: Dynamic DDCL tuy thuộc nhóm Lifelong/Curriculum nhưng **đòi hỏi toàn bộ tập dữ liệu và nhãn tĩnh có sẵn từ đầu** (để tính centroid, KDE 1D, chia bin và SMOTE), nên chưa mở rộng tự nhiên sang bài toán *online/streaming* hay *concept drift* (khi phân phối dịch chuyển theo thời gian, centroid và mật độ ban đầu trở nên lỗi thời).

---

## 2. Khảo sát tài liệu học thuật liên quan (căn cứ đánh giá điểm mạnh & điểm yếu)

### 2.1. Các bài báo mới trích dẫn DDCL (2024–2026)
Do Dynamic DDCL mới xuất bản năm 2025, số bài trích dẫn trực tiếp hiện còn ít và chủ yếu trích dẫn ở phần *Related Work / Baseline*:
- **EDCO: *Dynamic Curriculum Orchestration for Domain-specific LLM Fine-tuning*** (Pang et al., 2026 — arXiv/OpenReview): dẫn khung DDCL của Chaudhry & Sharma như đại diện cho curriculum dựa trên phân phối dữ liệu; đồng thời nhấn mạnh hạn chế của thang đo độ khó phân phối tĩnh trước sự dịch chuyển ranh giới suy luận của mô hình (họ chuyển sang dùng *inference entropy* động).
- **Bài nghiên cứu tối ưu hóa trên *Systems Engineering and Electronics* (`sys-ele.com`, 2025/2026):** trích dẫn trực tiếp Dynamic DDCL (2025) như hướng kết hợp phân phối dữ liệu với cơ chế tự điều nhịp (self-paced).

$\rightarrow$ **Nhận xét:** Chưa có công trình nào phản biện lý thuyết và tái lập sâu Dynamic DDCL như nhóm đang làm; các lập luận của nhóm có giá trị độc lập rõ ràng.

### 2.2. Các công trình nền tảng cùng dòng để đối chiếu
- **Jiang et al. (AAAI 2015) — *Self-Paced Curriculum Learning (SPCL)*:** Đã kết hợp prior (CL) và phản hồi mô hình (SPL) trong **một bài toán tối ưu thống nhất**. So chiếu với SPCL cho thấy Dynamic DDCL ghép hai bước rời rạc khiến bước SPL xóa thứ tự prior DDCL.
- **Wu, Dyer & Neyshabur (ICLR 2021) — *When Do Curricula Work?*:** Chứng minh trên dữ liệu sạch với đủ thời gian huấn luyện, sắp xếp curriculum hầu như không vượt trội `random-curricula` / i.i.d.; lợi ích thực sự chỉ rõ khi **có nhãn nhiễu** hoặc **ngân sách huấn luyện hạn chế** (rất khớp với kết quả tái lập Lab 1 của nhóm trên 10 dataset sạch).
- **Soviany et al. (IJCV 2022) & Wang et al. (IEEE TPAMI 2022) — *Curriculum Learning Surveys*:** Chỉ rõ ưu điểm nhẹ/không cần teacher của CL theo dữ liệu, nhược điểm nhạy thang loss & dễ lệch phân phối của ngưỡng cứng $\lambda$, và đánh đổi chi phí tính toán khi dùng ensemble.
- **Kuncheva & Whitaker (2003) & Caruana et al. (ICML 2004):** Độ đo đa dạng theo cặp không bảo đảm accuracy ensemble tăng; chọn lọc ensemble hiệu quả cần tối ưu trực tiếp lỗi tập thể trên validation.

---

## 3. Đề xuất 3 Điểm mạnh (có bằng chứng)

1. **S1 — Không cần mô hình giáo viên ngoài (Teacher-free & Model-agnostic):**
   - *Lập luận & bằng chứng:* Thay vì phải huấn luyện thêm một mạng giáo viên (transfer teacher) để chấm độ khó, DDCL chỉ khai thác phân phối nội tại của dữ liệu đầu vào (tâm lớp + KDE 1D). Nhờ vậy áp dụng được cho nhiều họ mô hình (MLP, SVM, Random Forest) với chi phí tiền xử lý nhẹ — nhóm đã chạy toàn bộ 10 dataset × 30 seed ngay trên CPU.
2. **S2 — Định hướng kết hợp đúng vấn đề nghiên cứu (Data Prior + Model Feedback):**
   - *Lập luận & bằng chứng:* Kế thừa tinh thần SPCL (Jiang et al., 2015), mục tiêu kết hợp cấu trúc phân phối (DDCL) với phản hồi năng lực mô hình (SPL) giải quyết đúng hai cực hạn chế của CL thuần (cố định, thiếu thích ứng) và SPL thuần (thiếu dẫn hướng ban đầu, dễ rơi vào cực tiểu xấu). Hướng kết hợp này phù hợp với xu thế các khảo sát CL (Soviany 2022; Wang 2022) và các nghiên cứu mới (EDCO 2026).
3. **S3 — Pipeline độc lập ổn định và tái lập được mặt bằng hiệu năng mô hình đơn:**
   - *Lập luận & bằng chứng:* Trong Lab 1 (1.800 run trên 10 benchmark), khi cài đặt độc lập đúng quy trình phân tầng 70/20/10, đa số ô mô hình đơn lẻ của nhóm bám sát số liệu bài báo (chênh $< 1{,}5$ điểm, không khác biệt có ý nghĩa thống kê sau hiệu chỉnh Holm ở 53/60 ô) với độ lệch chuẩn nhỏ hơn và đường loss hội tụ mượt.

---

## 4. So sánh 3 Ứng viên Điểm yếu lý thuyết (kèm Hướng tương lai)

| Mã | Hạn chế lý thuyết | Cốt lõi lập luận | Thí nghiệm kiểm chứng | Hướng tương lai gắn 1-1 | Trạng thái hiện tại |
|---|---|---|---|---|---|
| **W1** | **Bước Self-Paced (Thuật toán 2) xóa thứ tự DDCL & ngưỡng $\lambda$ không hiệu chỉnh** | (1) `sort(E)`/`sort(H)` theo loss làm dãy cập nhật **bất biến với thứ tự batch đầu vào** ở mọi $\lambda$ (thứ tự DDCL giữa các batch bị xóa). (2) Ngưỡng cứng $\lambda \in [0{,}4;\ 0{,}6]$ không đổi theo số lớp ($\ln K$) và sàn nhiễu nhãn ($H(\rho)$), dễ gây rỗng tập dễ lúc khởi động. | `TN1`–`TN4`: đảo/xáo thứ tự batch (đo $\Delta\theta$), so accuracy (A vs D/E1/E2), quét nhiễu nhãn $\rho \in [0;\ 0{,}4]$ và số lớp $K \in \{2, 3, 10, 26\}$. | Dùng prior DDCL mở rộng dần **tập ứng viên**, còn loss chỉ chọn trong tập đó theo **ngưỡng phân vị (quantile)** thay vì ngưỡng cứng. | **ĐÃ VIẾT XONG LÝ THUYẾT** *(file hạn chế SPL — đánh thẳng vào đóng góp chính)*. |
| **W2** | **DDCL Ensemble (Thuật toán 3) không bảo đảm lỗi bù trừ & thiếu đối chứng đa seed** | Khác phương pháp train không bảo đảm sai bù trừ (Kuncheva 2003); chưa tách phần đa dạng do phương pháp ($\Delta_{ij}$) khỏi đa dạng do random seed ($D_{ii}$); nếu xáo mẫu mỗi epoch (không SMOTE) thì biến thể chỉ khác thứ tự tương đương đổi seed; so 6 NN với 2 mô hình (NN+SVM) thiếu đối chứng 6-seed `No Curriculum` và bỏ ngỏ quy tắc hòa phiếu. | Thí nghiệm `A`–`D` trên 4 dataset (Haberman, Liver, Pima, New-Thyroid, 600 ep): so 6-seed `No Curriculum` (S) với 6 chiến lược DDCL (M+S) qua $\bar\Delta$, $G$, phân bố $S$, độ nhạy hòa phiếu. | **F4:** Thay vì ghép cứng mỗi chiến lược 1 mạng, **chọn lọc ensemble tham lam trên validation** từ thư viện nhiều phương pháp × nhiều seed (Caruana 2004). | **ĐÃ VIẾT XONG LÝ THUYẾT** *(file hạn chế Ensemble — đánh vào đóng góp phụ)*. |
| **W3** | **Giả định hình học "1 tâm lớp + khoảng cách Euclid" bị gãy** *(E1 trong `docs/05_EMPIRICS.md`)* | Chấm độ khó theo khoảng cách Euclid tới **1 centroid duy nhất** giả định mỗi lớp đơn đỉnh (unimodal) và mọi đặc trưng đều có ích. Khi lớp đa đỉnh (tâm rơi vào vùng trống/ranh giới) hoặc có nhiều chiều nhiễu, thang điểm dễ/khó bị đảo ngược hoặc thoái hóa thành nhiễu. *(Thêm nữa, ở bản gốc chạy SMOTE trước khi chấm mật độ làm bin thưa nhảy lên học sớm).* | Dữ liệu synthetic 2 lớp đa đỉnh có độ khó Bayes đã biết (upload HF có checksum) + thêm 0/5/20/100 cột nhiễu độc lập vào dataset thật, vẽ đường suy giảm accuracy & tương quan hạng. | Dùng **đa tâm lớp (multi-centroid / clustering theo lớp)** hoặc **khoảng cách có trọng số đặc trưng / học được** thay cho Euclid thô tới 1 tâm. | **MỚI CÓ KHUNG Ý TƯỞNG** *(trong `docs/05_EMPIRICS.md`, chưa viết mệnh đề chi tiết như W1, W2)*. |

*(Ngoài ra, thí nghiệm so sánh công bằng với `no_curriculum: shuffle` mỗi epoch ở `configs/single_model_empirical_base.yaml` & `single_model_empirical_ddcl.yaml` là bằng chứng bổ trợ rất tốt cho nhận định của Wu et al. 2021 và có thể đưa vào `README.md`.)*

---

## 5. Hai phương án chọn trục cho Poster A2 để nhóm bỏ phiếu chốt

### Phương án A — Tận dụng tối đa 2 bản lý thuyết đã viết sẵn (Nhanh & Chặt về toán)
- **Poster A2:** Chọn **W1 (Bước Self-Paced — đóng góp chính)** + **W2 (DDCL Ensemble — đóng góp phụ)**.
- **`README.md`:** Bổ sung kết quả thí nghiệm công bằng `empirical_base/ddcl` (+ thêm W3 nếu còn thời gian).
- *Ưu điểm:* Cả W1 và W2 đã hoàn chỉnh chứng minh toán học, thiết kế thí nghiệm, tiêu chí kết luận và bảng/hình; nhóm bắt tay vào code & chạy thí nghiệm được ngay.
- *Điểm cần chuẩn bị khi vấn đáp:* Giám khảo có thể hỏi vì sao đưa đóng góp phụ (Ensemble) lên Poster — trả lời rõ là bài báo tuyên bố tăng tới 27 điểm nhờ Ensemble (Abstract & Đóng góp #3) nên cần kiểm chứng trực diện.

### Phương án B — Đánh trọn 2 trụ cột của đóng góp chính Dynamic DDCL
- **Poster A2:** Chọn **W1 (nửa SPL động)** + **W3 (nửa DDCL hình học 1 tâm lớp)**.
- **`README.md`:** Đưa **W2 (DDCL Ensemble)** vào mục hạn chế bổ sung trong `README.md` (đúng quy định cho hạn chế thứ 3+).
- *Ưu điểm:* Đánh phủ 100% vào đóng góp chính của bài báo (cả khâu chấm điểm hình học lẫn khâu điều nhịp SPL), biểu đồ suy giảm theo độ đa đỉnh / chiều nhiễu rất trực quan trên Poster A2.
- *Điểm cần cân nhắc:* Nhóm cần viết thêm phần mệnh đề lý thuyết cho W3 (cỡ tương đương W1/W2) và publish bộ dữ liệu synthetic lên Hugging Face trước khi chạy final.

---

## 6. Việc cần làm ngay sau khi nhóm chốt phương án

1. **Chốt danh sách chính thức:** 3 điểm mạnh (S1–S3) + 2 hạn chế lên Poster (Phương án A hay B) + phân công người phụ trách từng cụm thí nghiệm.
2. **Kiểm tra config W&B trước khi chạy:** Đảm bảo mọi file YAML của Lab 2 đều có `tags: [empirical, ...]` (hoặc `demonstration`) và đặt **`run_suffix` riêng** để không trùng ID / ghi đè các run Lab 1 trên project `dynamic-ddcl`. *(Lưu ý: `configs/single_model_empirical_ddcl.yaml` hiện đang để sót tag `reproduction` và `run_suffix: ""` — cần sửa trước khi chạy).*
3. **Code, chạy thực nghiệm & đẩy W&B:** Lưu đầy đủ dự đoán/metrics, đồng bộ lên W&B bằng `tools/wandb/sync_wandb.py` và `update_wandb_summaries.py`, tạo W&B Report cho Lab 2.
4. **Cập nhật `README.md` & Dựng Poster 1 trang dọc A2 (`.pptx`):** Ghép cặp *Lý thuyết $\leftrightarrow$ Biểu đồ + Link W&B*, chuẩn bị câu hỏi phản biện cho buổi Poster Workshop.
