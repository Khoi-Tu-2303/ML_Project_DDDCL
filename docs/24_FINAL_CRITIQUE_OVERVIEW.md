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

## 3. Đề xuất 3 Điểm mạnh (có bằng chứng từ phần Đọc hiểu & Tái hiện)

> *Nguyên tắc:* Theo quy định môn học, mỗi điểm mạnh phải lập luận bằng bằng chứng cụ thể từ phần Đọc hiểu (M2) hoặc Tái hiện (Lab 1), không khẳng định suông và không mâu thuẫn với các hạn chế W1/W3.

1. **S1 — Không cần mô hình giáo viên ngoài (Teacher-free & Model-agnostic) và tiền xử lý nhẹ:**
   - *Nguồn bằng chứng:* Đọc hiểu (phân tích độ phức tạp & đối chiếu tiền nhiệm) + Tái hiện Lab 1.
   - *Lập luận có căn cứ:* Nhiều phương pháp CL kinh điển (như Transfer Teacher — Weinshall et al. 2018; Hacohen & Weinshall 2019; tổng hợp trong Wang et al. 2022 & Soviany et al. 2022) bắt buộc phải huấn luyện trước một mô hình giáo viên lớn để chấm độ khó, làm tăng đáng kể chi phí tính toán. Ngược lại, DDCL chỉ tính tâm lớp $O(Nd)$ và chiếu dữ liệu $d$ chiều về **khoảng cách 1 chiều rồi chạy KDE 1D** ($O(NG)$ với lưới $G$ cố định), tránh được lời nguyền số chiều của ước lượng mật độ đa chiều, đồng thời **độc lập với họ mô hình** (áp dụng được cho MLP, SVM, Random Forest như Static DDCL 2024 đã thử).
   - *Bằng chứng tái hiện Lab 1:* Nhóm chạy độc lập toàn bộ **1.800 run** (10 dataset × 6 chiến lược × 30 seed, lớn nhất 7.797 mẫu × 617 chiều ở ISOLET) hoàn toàn trên CPU với chi phí bước chuẩn bị curriculum rất nhỏ.

2. **S2 — Chia mật độ theo từng lớp và tích hợp cân bằng cục bộ trong bin:**
   - *Nguồn bằng chứng:* Đọc hiểu (Algorithm 1 & đối chiếu survey CL — Soviany et al. 2022, Wang et al. 2022).
   - *Lập luận có căn cứ:* Các khảo sát CL chỉ ra một rủi ro phổ biến của curriculum theo độ khó: lớp thiểu số thường rơi vào vùng mật độ thấp/khó nên bị trì hoãn học, gây lệch phân phối huấn luyện ở các epoch đầu. DDCL thiết kế **chia bin riêng trong từng lớp rồi gộp các bin cùng mức độ khó giữa các lớp**, kết hợp tùy chọn oversampling (SMOTE) cục bộ trong các bin ít mẫu. Cách thiết kế theo từng lớp này đảm bảo **mọi lớp đều xuất hiện ngay từ các bin đầu**, giảm nguy cơ lệch lớp ban đầu so với việc đo mật độ toàn cục không phân lớp.

3. **S3 — Tích hợp gọn ý tưởng Prior + Feedback và tái lập ổn định mặt bằng hiệu năng ở mô hình đơn:**
   - *Nguồn bằng chứng:* Đọc hiểu (đối chiếu CL/SPL tiền nhiệm) + Số liệu Tái hiện Lab 1 (W&B `dynamic-ddcl`).
   - *Lập luận có căn cứ:* Về thiết kế bài toán, Dynamic DDCL nhắm đúng khoảng trống giữa CL tĩnh (thiếu phản hồi từ mô hình — Bengio et al. 2009) và SPL thuần (thiếu tri thức dữ liệu ban đầu — Kumar et al. 2010), nhưng triển khai theo vòng lặp batch gọn nhẹ, không đòi hỏi giải bài toán tối ưu song song có thêm biến trọng số từng mẫu như SPCL (Jiang et al., AAAI 2015).
   - *Bằng chứng tái hiện Lab 1 (W&B):* Khi nhóm cài đặt độc lập từ mô tả bài báo trên cả **60 ô** (10 dataset × 6 chiến lược, 30 seed mỗi ô), độ lệch tuyệt đối trung bình giữa nhóm và bài báo chỉ **0,99 điểm %** (trung vị độ lệch tương đối **0,70%**), và **53/60 ô không có khác biệt có ý nghĩa thống kê** sau hiệu chỉnh Holm ($p_{\text{Holm}} \ge 0{,}05$). Điều này chứng minh pipeline mô hình đơn đạt mặt bằng hiệu năng ổn định và khả thi trong thực tế.

---

## 4. So sánh 3 Ứng viên Điểm yếu lý thuyết (kèm Hướng tương lai)

| Mã | Hạn chế lý thuyết | Cốt lõi lập luận | Thí nghiệm kiểm chứng | Hướng tương lai gắn 1-1 | Trạng thái hiện tại |
|---|---|---|---|---|---|
| **W1** | **Bước Self-Paced (Thuật toán 2) xóa thứ tự DDCL & ngưỡng $\lambda$ không hiệu chỉnh** | (1) `sort(E)`/`sort(H)` theo loss làm dãy cập nhật **bất biến với thứ tự batch đầu vào** ở mọi $\lambda$ (thứ tự DDCL giữa các batch bị xóa). (2) Ngưỡng cứng $\lambda \in [0{,}4;\ 0{,}6]$ không đổi theo số lớp ($\ln K$) và sàn nhiễu nhãn ($H(\rho)$), dễ gây rỗng tập dễ lúc khởi động. | `TN1`–`TN4`: đảo/xáo thứ tự batch (đo $\Delta\theta$), so accuracy (A vs D/E1/E2), quét nhiễu nhãn $\rho \in [0;\ 0{,}4]$ và số lớp $K \in \{2, 3, 10, 26\}$. | Dùng prior DDCL mở rộng dần **tập ứng viên**, còn loss chỉ chọn trong tập đó theo **ngưỡng phân vị (quantile)** thay vì ngưỡng cứng. | **ĐÃ VIẾT XONG LÝ THUYẾT** *(file hạn chế SPL — đánh thẳng vào đóng góp chính)*. |
| **W2** | **DDCL Ensemble (Thuật toán 3) không bảo đảm lỗi bù trừ & thiếu đối chứng đa seed** | Khác phương pháp train không bảo đảm sai bù trừ (Kuncheva 2003); chưa tách phần đa dạng do phương pháp ($\Delta_{ij}$) khỏi đa dạng do random seed ($D_{ii}$); nếu xáo mẫu mỗi epoch (không SMOTE) thì biến thể chỉ khác thứ tự tương đương đổi seed; so 6 NN với 2 mô hình (NN+SVM) thiếu đối chứng 6-seed `No Curriculum` và bỏ ngỏ quy tắc hòa phiếu. | Thí nghiệm `A`–`D` trên 4 dataset (Haberman, Liver, Pima, New-Thyroid, 600 ep): so 6-seed `No Curriculum` (S) với 6 chiến lược DDCL (M+S) qua $\bar\Delta$, $G$, phân bố $S$, độ nhạy hòa phiếu. | **F4:** Thay vì ghép cứng mỗi chiến lược 1 mạng, **chọn lọc ensemble tham lam trên validation** từ thư viện nhiều phương pháp × nhiều seed (Caruana 2004). | **ĐÃ VIẾT XONG LÝ THUYẾT** *(file hạn chế Ensemble — đánh vào đóng góp phụ)*. |
| **W3** | **Giả định hình học "1 tâm lớp + khoảng cách Euclid" bị gãy** *(E1 trong `docs/05_EMPIRICS.md`)* | Chấm độ khó theo khoảng cách Euclid tới **1 centroid duy nhất** giả định mỗi lớp đơn đỉnh (unimodal) và mọi đặc trưng đều có ích. Khi lớp đa đỉnh (tâm rơi vào vùng trống/ranh giới) hoặc có nhiều chiều nhiễu, thang điểm dễ/khó bị đảo ngược hoặc thoái hóa thành nhiễu. *(Thêm nữa, ở bản gốc chạy SMOTE trước khi chấm mật độ làm bin thưa nhảy lên học sớm).* | Dữ liệu synthetic 2 lớp đa đỉnh có độ khó Bayes đã biết (upload HF có checksum) + thêm 0/5/20/100 cột nhiễu độc lập vào dataset thật, vẽ đường suy giảm accuracy & tương quan hạng. | Dùng **đa tâm lớp (multi-centroid / clustering theo lớp)** hoặc **khoảng cách có trọng số đặc trưng / học được** thay cho Euclid thô tới 1 tâm. | **MỚI CÓ KHUNG Ý TƯỞNG** *(trong `docs/05_EMPIRICS.md`, chưa viết mệnh đề chi tiết như W1, W2)*. |

*(Ngoài ra, thí nghiệm so sánh công bằng với `no_curriculum: shuffle` mỗi epoch ở `configs/single_model_empirical_base.yaml` & `single_model_empirical_ddcl.yaml` là bằng chứng bổ trợ rất tốt cho nhận định của Wu et al. 2021 và có thể đưa vào `README.md`.)*

### Kết quả W1 đã chọn cho poster

- **TN1–TN2 — Ảnh hưởng của thứ tự batch.** Khi giữ nguyên thành phần từng batch, đảo hoặc xáo thứ tự batch cho chênh lệch trọng số lớn nhất bằng **0** ở cả **13/13 tổ hợp** bộ dữ liệu–thiết lập ngưỡng đáp ứng tiêu chí kiểm chứng TN1. Trên Pima với $\lambda = 0{,}4$, chia lại mẫu vào các batch cho chênh lệch trọng số lớn nhất **0,1493**. Trong TN2, cả 6 khoảng tin cậy 95% của chênh lệch accuracy so với cấu hình A đều chứa 0 trên Pima và Haberman (30 seed mỗi tập). [Hình F1 trên Pima](../figures/w1/F1_order_invariance_pima.png) · [Run đảo batch](https://wandb.ai/dnphat/dynamic-ddcl/runs/TN1-pima-lam0.4-condB-s0) · [Run xáo batch](https://wandb.ai/dnphat/dynamic-ddcl/runs/TN1-pima-lam0.4-condC-s0)
- **TN3–TN4 — Độ nhạy của ngưỡng loss cố định.** Khi tăng nhiễu nhãn từ 0% lên 30% trong TN3, tỷ lệ batch trên tập đánh giá đáp ứng $L_b < \lambda$ giảm từ **100% xuống 0%** với $\lambda = 0{,}4$ và từ **100% xuống 16,77%** với $\lambda = 0{,}6$. Trong TN4a với 26 lớp, tập đánh giá có **0% batch đạt ngưỡng** ở cả hai mức trong 40 epoch. [Hình F2 về nhiễu nhãn](../figures/w1/F2_noise_acceptance.png) · [Run TN3 ở 30% nhiễu](https://wandb.ai/dnphat/dynamic-ddcl/runs/TN3-rho0.30-s0) · [Run TN4a với 26 lớp](https://wandb.ai/dnphat/dynamic-ddcl/runs/TN4a-K26-s0)

Các bảng tổng hợp và hình gốc nằm trong run tổng hợp W1. [Báo cáo W1](https://wandb.ai/dnphat/dynamic-ddcl/reports/W1-Self-Paced-Learning-Critique-Order-Invariance-and-Fixed-Threshold-Behavior--VmlldzoxODQwNTY3Mw) · [Run tổng hợp W1](https://wandb.ai/dnphat/dynamic-ddcl/runs/w1-spl-critique-summary)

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
