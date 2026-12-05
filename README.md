# Tái lập độc lập và đánh giá thực nghiệm Dynamic DDCL

Repository của **Nhóm 9**, môn Nhập Môn Học Máy. Nhóm tái lập độc lập và đánh giá bài báo:

> S. Chaudhry and A. Sharma, "Dynamic data distribution-based curriculum learning," *Information Sciences*, vol. 702, Art. no. 121924, 2025, doi: [10.1016/j.ins.2025.121924](https://doi.org/10.1016/j.ins.2025.121924).

| Tài nguyên | Đường dẫn |
|---|---|
| GitHub (repo này) | https://github.com/Khoi-Tu-2303/ML_Project_DDDCL |
| Dataset trên Hugging Face | https://huggingface.co/datasets/KieranTuVanKhoi/dynamic-ddcl-benchmarks |
| Project W&B công khai | https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl |
| Code tác giả (chỉ dùng để đối chiếu) | https://github.com/ECOLS-research-group/DDCL (commit `c72c344`) |

## Mục lục

1. [Giới thiệu bài báo và phạm vi tái lập](#1-giới-thiệu-bài-báo-và-phạm-vi-tái-lập)
2. [Cài đặt môi trường](#2-cài-đặt-môi-trường)
3. [Cách chạy](#3-cách-chạy)
4. [Bảng ánh xạ thí nghiệm](#4-bảng-ánh-xạ-thí-nghiệm)
5. [Cấu trúc repository](#5-cấu-trúc-repository)

---

## 1. Giới thiệu bài báo và phạm vi tái lập

### 1.1. Bài toán

Dữ liệu thực tế thường mất cân bằng, có mẫu trùng lặp và nhãn không nhất quán, nên mô hình phân loại khó hội tụ về lời giải tốt. Bài báo tác động vào quá trình huấn luyện bằng cách chọn **thứ tự đưa mẫu vào mô hình**.

### 1.2. Khoảng trống nghiên cứu

| Phương pháp | Tri thức định sẵn | Phản hồi từ mô hình | Hạn chế |
|---|:-:|:-:|---|
| Curriculum Learning (CL) | ✓ | × | Thứ tự mẫu cố định trước, không thích ứng khi huấn luyện |
| Self-Paced Learning (SPL) | × | ✓ | Sắp mẫu dễ → khó theo loss của mô hình, nhưng bỏ qua tri thức định sẵn nên dễ overfit |
| **Dynamic DDCL (đề xuất)** | ✓ | ✓ | Kết hợp hai phía |

### 1.3. Phương pháp

**Dynamic DDCL = Static DDCL + SPL.**

- **Static DDCL** (Chaudhry & Sharma, IEEE Access 2024) chấm độ khó của mẫu theo phân phối dữ liệu trong từng lớp. Mẫu gần tâm lớp, nằm ở vùng mật độ cao là mẫu dễ. Mẫu xa tâm lớp, nằm ở vùng mật độ thấp là mẫu khó. Có hai cách chấm điểm:
  - **DDCL-Point**: xếp mẫu theo khoảng cách chuẩn hóa tới tâm lớp, tăng dần.
  - **DDCL-Density**: chia khoảng cách thành các bin bằng KDE 1D, bin đông mẫu được học trước.
- **SPL trên nền Static DDCL**: dùng thứ tự dễ → khó của Static DDCL để chia batch. Mỗi epoch, mô hình đo loss $L_b$ của từng batch và chỉ học các batch dễ ($L_b < \lambda$). Khi đã học tốt phần dễ thì đưa batch khó trở lại và nới ngưỡng: $\lambda_{e+1} = \min(0.6,\ 1.1\,\lambda_e)$, bắt đầu từ $\lambda = 0.4$.

Pipeline gồm 4 khối:

1. **Tiền xử lý hình học**: tâm lớp, khoảng cách Euclid chuẩn hóa theo lớp, KDE 1D (nhân Gauss, bandwidth Scott, lưới 1 000 điểm).
2. **Phân vùng và cân bằng**: chia bin theo mật độ, gộp các bin cùng mức khó giữa các lớp, oversampling bằng SMOTE ($k = 3$) trong bin.
3. **Chấm điểm và sắp xếp**: DDCL-Point hoặc DDCL-Density, cho ra curriculum.
4. **Huấn luyện tự điều nhịp**: loss theo batch, tách batch dễ/khó, nới $\lambda$.

### 1.4. Đóng góp của bài báo

1. Đề xuất Dynamic DDCL với hai chiến lược mới, **SP DDCL-Density** và **SP DDCL-Point**.
2. Ưu tiên mẫu theo **phân phối nội tại của dữ liệu**, thay cho các heuristic bên ngoài như độ bất định hay số hạng chính quy hóa.
3. Đề xuất **DDCL Ensemble**: bỏ phiếu đa số giữa 6 mạng huấn luyện theo 6 chiến lược. Bài báo báo cáo ensemble này vượt Standard Ensemble (1 NN + 1 SVM).

### 1.5. Phạm vi tái lập

Nhóm chọn **Full scope**: chạy lại toàn bộ các thí nghiệm chính của bài báo trên cùng 10 dataset.

- **Table 1 và Table 2**: 6 chiến lược (No Curriculum, DDCL-Density, DDCL-Point, Self-Paced, SP DDCL-Density, SP DDCL-Point) trên 10 dataset, 30 seed mỗi ô.
- **Table 3**: Standard Ensemble và DDCL Ensemble trên 6 dataset, 30 seed.
- **Phân tích độ lệch có kiểm chứng**: chạy code gốc của tác giả, so sánh hai pipeline, rồi chạy thêm các thí nghiệm đổi từng yếu tố một (kiến trúc mạng, thứ tự mẫu, cách cài SPL, dữ liệu ensemble, khởi tạo).

Lý do chọn Full scope: các dataset đều nhỏ (lớn nhất 7 797 mẫu) và mạng là MLP, nên toàn bộ ma trận thí nghiệm chạy được trên CPU.

### 1.6. Thiết lập thực nghiệm

| Dataset | N | d | C | Nguồn |
|---|--:|--:|--:|---|
| Haberman | 306 | 3 | 2 | UCI |
| New-Thyroid | 215 | 5 | 3 | UCI |
| Banknote | 1 372 | 4 | 2 | UCI |
| ISOLET | 7 797 | 617 | 26 | UCI |
| Breast Cancer (Diagnostic) | 569 | 30 | 2 | UCI |
| Cancer | 457 | 9 | 2 | Repo tác giả |
| Liver Disorder | 345 | 6 | 2 | UCI |
| Pima Diabetes | 768 | 8 | 2 | Repo tác giả |
| Clean1 | 476 | 166 | 2 | UCI |
| Optical Digits | 3 823 | 64 | 10 | UCI |

- **Chia dữ liệu**: 70/20/10, phân tầng theo nhãn. Scaler chỉ fit trên tập train.
- **Seed**: 30 seed, từ 0 đến 29. Mỗi seed cố định split, trọng số khởi tạo và thứ tự dữ liệu. Sáu chiến lược dùng chung seed.
- **Mạng nơ-ron**: MLP $d \to 64 \to 32 \to$ đầu ra, ReLU, không dropout.
- **SVM** (thành viên của Standard Ensemble): $C = 1$, nhân RBF, $\gamma$ = `scale`, StandardScaler.
- **Huấn luyện**: Adam, lr = 0.001, batch 32, $\lambda$ từ 0.4 lên 0.6 với hệ số 1.1, 200 epoch. Mỗi thành viên ensemble học 600 epoch.
- **Môi trường**: Windows 11, Python 3.11.9, PyTorch 2.5.1 (CPU), scikit-learn 1.5.1.

---

## 2. Cài đặt môi trường

### 2.1. Cấu trúc thư mục

Repo tác giả nằm **cùng cấp** với repo nhóm. Mọi môi trường Python đều nằm trong `ML_Project_DDDCL`.

```
<thư mục làm việc>/
├── ML_Project_DDDCL/      # repo này
└── DDCL/                  # clone repo tác giả, commit c72c344
```

### 2.2. Clone repo

PowerShell trên Windows, chạy từ `<thư mục làm việc>`:

```powershell
git clone https://github.com/Khoi-Tu-2303/ML_Project_DDDCL.git

# Chỉ cần nếu muốn chạy các thí nghiệm đối chiếu code tác giả:
git clone https://github.com/ECOLS-research-group/DDCL.git
git -C DDCL checkout c72c344
```

Code tác giả chỉ dùng để chạy và so sánh đầu ra. Không file nào của tác giả được sao chép vào `src/`, và không file nào trong `DDCL/` bị sửa.  Dữ liệu tác giả nằm trong `DDCL/RealData/`:

- `RealData/ecols/`: các dataset đầy đủ. Script chạy code tác giả đọc ở đây.
- `RealData/ensemble/`: cặp file `<Tên>.csv` (train) và `<Tên>_test.csv` (test cố định) mà tác giả dùng cho Table 3.

Pipeline của nhóm tìm dữ liệu tác giả ở `../DDCL/RealData` theo mặc định. Muốn đặt chỗ khác thì khai báo khóa `author_data_dir` trong config ensemble.

### 2.3. Môi trường Python

```powershell
cd ML_Project_DDDCL

# Môi trường chính (bắt buộc)
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps      # cài gói dddcl (src/dddcl) ở chế độ editable
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m dddcl.cli doctor                # kiểm tra môi trường
```

`requirements.in` pin các thư viện trực tiếp. `requirements.txt` là bản lock đầy đủ có hash cho Windows và Python 3.11.

---

## 3. Cách chạy

Mọi lệnh trong mục này chạy từ thư mục `ML_Project_DDDCL`, trừ khi ghi khác. Dưới đây viết `python` thay cho `.\.venv\Scripts\python.exe`.

### 3.1. Dữ liệu

Không có bước chuẩn bị dữ liệu thủ công. Khi chạy, loader tải CSV từ Hugging Face theo `configs/data_hf.json`:

```json
{
  "repo_id": "KieranTuVanKhoi/dynamic-ddcl-benchmarks",
  "revision": "7cd02420e3e7a888181da9d22af3301fa8308c87",
  "manifest_sha256": "a7ca572a…"
}
```

Dataset được ghim theo commit, và loader kiểm tra SHA-256 của manifest và của từng file. File tải về nằm trong cache `.cache/huggingface`. Nếu thư mục `hf_release/` có sẵn `manifest.json`, loader dùng bản cục bộ này trước.

```powershell
python -m dddcl.cli data-check --config configs/data_hf.json --dataset all   # tải và kiểm tra cả 10 dataset
python -m dddcl.cli make-splits --config configs/single_model.yaml           # tùy chọn: sinh trước split cho 30 seed
```

Split được ghi vào `outputs/splits/<dataset>/seed_<n>.json`. Bước `make-splits` không bắt buộc, vì runner tự sinh và lưu split khi chưa có.

### 3.2. Seed và khả năng chạy lại

- Danh sách seed nằm ở khóa `seeds` trong config (mặc định 0 đến 29). Runner đặt seed cho numpy, random và torch theo seed của run. Cùng một seed cho cùng split, cùng trọng số khởi tạo và cùng thứ tự batch.
- Mỗi run xong được đánh dấu bằng `status.json`. Chạy lại cùng một lệnh thì run đã xong được bỏ qua, run dở dang được tiếp tục từ checkpoint. `--no-resume` bỏ qua checkpoint.


### 3.3. Các script chạy

#### `tools/run/run_single_model.py`: 6 chiến lược trên từng mô hình đơn (Table 1 và Table 2)

```powershell
python tools/run/run_single_model.py --dataset all                                  # 10 dataset × 6 chiến lược × 30 seed
python tools/run/run_single_model.py --dataset haberman                             # một dataset
python tools/run/run_single_model.py --config configs/single_model.yaml --dataset all
```

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--config` | `configs/single_model.yaml` | File cấu hình |
| `--dataset` | `all` | Một id trong `datasets` của config, hoặc `all` |
| `--no-resume` | tắt | Không tiếp tục từ checkpoint |

Kết quả ghi vào `<runs_dir>/<dataset>_<strategy>_s<seed>/` (mặc định `outputs/single_model/`), gồm `metrics.json`, `trace.jsonl` (loss và accuracy theo epoch), `predictions.csv`, `resolved_config.json` và `status.json`.

#### `tools/run/run_ensemble.py`: Standard Ensemble và DDCL Ensemble (Table 3)

```powershell
python tools/run/run_ensemble.py --dataset all                                      # 6 dataset × 2 ensemble × 30 seed
python tools/run/run_ensemble.py --config configs/ensemble.yaml --dataset haberman
```

Tham số giống `run_single_model.py`, config mặc định là `configs/ensemble.yaml`. Mỗi lượt (dataset, ensemble, seed) huấn luyện mới các mạng thành viên với `epochs` của config (600). Mạng thành viên ghi vào `<runs_dir>/members/`. Mạng `no_curriculum` dùng chung cho cả hai ensemble của cùng seed nên chỉ huấn luyện một lần. Sau đó script bỏ phiếu và ghi `<runs_dir>/<dataset>_<ensemble>_s<seed>/metrics.json`. Hai ensemble được hỗ trợ:

- `ddcl_6strategy`: bỏ phiếu đa số giữa 6 mạng. Khi hòa phiếu, chọn lớp có tần suất cao hơn trong tập train.
- `standard_nn_svm`: 1 mạng (chiến lược chọn ở `standard_ensemble.nn_strategy`) và 1 SVM RBF.

#### Các khóa config dùng để chạy lại thí nghiệm phân tích độ lệch

Hai script trên đọc toàn bộ thiết lập từ YAML. Các thí nghiệm ở mục 4 chỉ đổi đúng một nhóm khóa so với config mặc định:

| Khóa | Giá trị | Tác dụng |
|---|---|---|
| `architecture` | `configs/architecture/default.yaml` \| `configs/architecture/author.yaml` | Mạng 64-32 của nhóm, hoặc mạng riêng của từng dataset theo bảng siêu tham số của tác giả |
| `train_order.no_curriculum`, `.curriculum_density`, `.curriculum_point` | `default` \| `author` | Thứ tự mẫu của nhóm (hoán vị theo seed, sắp theo khoảng cách trong bin) hoặc của tác giả (các mẫu cùng lớp xếp liền khối) |
| `train_order.no_curriculum` | `shuffle` | Giá trị riêng của khóa này: từ thứ tự `default`, xáo lại mẫu và chia batch lại ở mỗi epoch. Hoán vị chỉ phụ thuộc (seed, epoch) nên chạy lại cùng seed cho cùng kết quả. Chỉ strategy `no_curriculum` xáo, `self_paced` vẫn chạy như `default` |
| `spl.algorithm`, `spl.warmup_epochs` | `default`/`0` \| `author`/`10` | SPL của nhóm, hoặc SPL kiểu tác giả: warm-up 10 epoch, sau đó chỉ học tập batch dễ |
| `smote.enabled` | `false` \| `true` | Bật SMOTE trong bin (tắt trong mọi kết quả chính). Thứ tự Density `default` chỉ đếm mẫu thật khi xếp hạng bin và vẫn huấn luyện trên các mẫu tổng hợp; thứ tự `author` đếm cả mẫu tổng hợp |
| `author_dataset` | `false` \| `true` | Chỉ có ở config ensemble. Dùng cặp file train/test ensemble của tác giả thay cho split 70/20/10 |
| `independent_init` | `false` \| `true` | Chỉ có ở config ensemble. Mỗi thành viên có seed khởi tạo trọng số riêng |
| `independent_split` | `false` \| `true` | Chỉ có ở config ensemble. Mỗi thành viên có tập validation riêng, tập test giữ nguyên |
| `runs_dir` | đường dẫn | Thư mục kết quả. Nên đặt riêng cho mỗi biến thể để không lẫn với run chính |

#### Ghi lên W&B (cần có api key)

Khóa `tracking` trong config điều khiển việc log:

- `mode`: `online` (log trực tiếp), `offline` (ghi vào `<run_dir>/wandb/`, đẩy lên sau) hoặc `disabled`.
- `project`: `dynamic-ddcl`.
- `run_suffix`: W&B id của run chính là run id `<dataset>_<strategy>_s<seed>`. Khi log một biến thể vào cùng project, đặt `run_suffix` (ví dụ `author_arch`) để không ghi đè run chính.

Với run offline, đẩy lên W&B và bổ sung metric test bằng môi trường W&B:

```powershell
.\.venv-wandb\Scripts\python.exe tools/wandb/sync_wandb.py outputs/single_model --project dynamic-ddcl --dry-run
.\.venv-wandb\Scripts\python.exe tools/wandb/sync_wandb.py outputs/single_model --project dynamic-ddcl
.\.venv-wandb\Scripts\python.exe tools/wandb/update_wandb_summaries.py outputs/single_model --project dynamic-ddcl --apply
```

## 4. Bảng ánh xạ thí nghiệm

Mỗi dòng ứng với một thí nghiệm trong slide. Report W&B là các report mà slide trích dẫn. Mọi report nằm trong project [`dynamic-ddcl`](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl).

| # | Thí nghiệm | Script sinh ra | W&B | Run cho thấy điều gì |
|--:|---|---|---|---|
| 1 | So sánh Dynamic DDCL và Static DDCL: 6 chiến lược × 10 dataset × 30 seed, kèm biểu đồ loss | `tools/run/run_single_model.py --dataset all` với `configs/single_model.yaml`; biểu đồ loss: `tools/plot/plot_error_loss.py --config configs/plot/error_loss.yaml` | [Test accuracy of six training strategies on benchmark datasets](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl/reports/Test-accuracy-of-six-training-strategies-on-benchmark-datasets--VmlldzoxODM0NDY0NA), [Error Loss per Dataset](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl/reports/Error-Loss-per-Dataset--VmlldzoxODM0NTAzMQ) | Phần lớn các ô lệch paper dưới 1.5 điểm. Haberman cao hơn paper 2.5–5.5 điểm. ISOLET thấp hơn 0.7–1.0 điểm ở cả 6 chiến lược (p < 0.001). Train loss trung bình 30 seed giảm đều, không có các đỉnh dao động như hình loss Clean1 của paper. |
| 2 | So sánh Standard Ensemble và DDCL Ensemble | `tools/run/run_ensemble.py --dataset all` với `configs/ensemble.yaml` (thành viên 600 epoch) | [Test Accuracy of Standard Ensemble and DDCL Ensemble on Benchmark Datasets](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl/reports/Test-Accuracy-of-Standard-Ensemble-and-DDCL-Ensemble-on-Benchmark-Datasets--VmlldzoxODM0NTE0OQ) | Nhóm thấp hơn paper ở cả 6 dataset, lệch nhiều nhất ở Haberman, Liver và Pima (14–29 điểm). |
| 3 | So sánh ảnh hưởng khi chọn kiến trúc mạng của nhóm và của tác giả | `tools/experiment/run_author_arch.py --dataset all` (mạng ở `configs/architecture/author.yaml`); ablation từng yếu tố trên Clean1: `tools/experiment/run_clean1_arch_ablation.py <relu\|nodrop\|relu_nodrop\|small\|tanh6432>`; bảng: `tools/analysis/author_arch_table.py`, `tools/analysis/haberman_arch_table.py`, `tools/analysis/clean1_arch_ablation_table.py` | [Test Accuracy of the Group Pipeline with the Authors' Architecture on Benchmark Datasets](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl/reports/Test-Accuracy-of-the-Group-Pipeline-with-the-Authors-Architecture-on-Benchmark-Datasets--VmlldzoxODM0NTMwNA), [Error Loss per Dataset with the Authors' Architecture](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl/reports/Error-Loss-per-Dataset-with-the-Authors-Architecture--VmlldzoxODM0NTMyMw) | Chỉ đổi mạng 64-32 của nhóm sang mạng của tác giả. Trên Haberman, mạng 5 lớp ẩn (352-512-16-16-16) khớp cả nhiễu nhãn (train loss 0.120, test loss 1.888) và kéo accuracy về mức paper (p ≥ 0.18). Trên Clean1, dropout 0.1 trước lớp ra gây đỉnh loss ở 110/180 run, bỏ dropout thì còn 1/180. |
| 4 | Sắp xếp thứ tự mẫu: No Curriculum, DDCL-Point, DDCL-Density | `tools/run/run_single_model.py` với `train_order` = `author` cho cả ba nhóm và `runs_dir: outputs/runs_final_class_blocks`; phân tích: `tools/experiment/group_order_shuffle_vs_block.py`; hình: `tools/plot/plot_loss_order_compare.py` | [Class-Ordered Training Data on No Curriculum per Dataset](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl/reports/Class-Ordered-Training-Data-on-No-Curriculum-per-Dataset--VmlldzoxODM0NTM2NQ) | Khi mẫu cùng lớp xếp liền khối như code tác giả, mỗi batch gần như chỉ có một lớp (độ thuần 0.991, so với 0.585 khi hoán vị, trên Banknote). No Curriculum khi đó hội tụ chậm hơn hai chiến lược Static DDCL. |
| 5 | Triển khai Self-Paced Learning | `tools/experiment/spl_factor_ablation.py <out_dir> <dataset> <strategy> both 0 29` (tương đương `spl.algorithm: author`, `spl.warmup_epochs: 10`); bảng: `tools/analysis/analyze_spl_factor_ablation.py`, `tools/analysis/analyze_spl_all_datasets.py` | [Authors-Style Self-Paced Learning per Dataset](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl/reports/Authors-Style-Self-Paced-Learning-per-Dataset--VmlldzoxODM0NTQwNA) | SPL kiểu tác giả (warm-up 10 epoch, chỉ học tập batch dễ) giảm số bước cập nhật trọng số từ khoảng 28 500–31 100 xuống 16 800. Optical Digits khi đó đạt 98.1, sát paper (98.2–98.4). |
| 6 | Ensemble: tác động của dữ liệu tác giả, split độc lập và khởi tạo độc lập | `tools/experiment/run_group_pipeline_on_author_files_all.sh` (ô S, gọi `group_pipeline_on_author_files.py`) và `tools/experiment/run_ensemble_member_independence_all.sh` (ô I, V, IV, gọi `ensemble_member_independence.py`) | [Independent Initialization and Validation Split in the DDCL Ensemble on the Authors' Data](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl/reports/Independent-Initialization-and-Validation-Split-in-the-DDCL-Ensemble-on-the-Authors-Data--VmlldzoxODM0NTQ1MQ) | Chỉ đổi sang file train/test của tác giả đã đưa DDCL Ensemble trên Haberman từ 69.2 lên 95.8. Thêm khởi tạo và split độc lập thì đạt 97.7, sát paper (96.8). |

### 4.1. Hạn chế 1: điểm độ khó hình học của DDCL không nhìn thấy lớp còn lại

#### Lập luận

DDCL chấm độ khó của mẫu (x, y) từ khoảng cách chuẩn hóa tới tâm lớp của chính nó, `‖x − μ_y‖ / s_y`, nên chỉ dùng dữ liệu của lớp y. Độ khó phân loại `1 − p(y|x)` lại phụ thuộc mọi lớp. Nếu tịnh tiến riêng một lớp, mọi khoảng cách trong từng lớp giữ nguyên, nên **thứ tự curriculum không đổi** trong khi độ khó phân loại có thể đổi hoàn toàn. Giả định ngầm "xa tâm là khó" vì vậy không được bảo đảm: nó đúng hay ngược tùy vị trí tương đối giữa các lớp.

Hai thí nghiệm dưới đây lần lượt hỏi: trên dữ liệu thật, điểm có tương quan với độ khó không (E1), và một thứ tự lấy từ phản hồi của mô hình cho kết quả huấn luyện thế nào (E2). Tags W&B: `empirical`, `score_difficulty` (E1); `empirical`, `oracle_order` (E2).

| # | Thí nghiệm | Script sinh ra | W&B | Run cho thấy điều gì |
|--:|---|---|---|---|
| E1 | Dữ liệu thật: tương quan Spearman giữa điểm DDCL Point, DDCL Density và độ khó ngoài mẫu | `tools/analysis/score_vs_heldout_difficulty.py` | [Do the DDCL Difficulty Scores Measure Difficulty?](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl/reports/Do-the-DDCL-Difficulty-Scores-Measure-Difficulty?--VmlldzoxODQwODI1Mw==)| Điểm DDCL tương quan hạng yếu với độ khó. |
| E2 | Huấn luyện theo thứ tự độ khó phản hồi từ mô hình, so với No Curriculum, DDCL Point và DDCL Density: 5 dataset × 4 thứ tự × 30 seed | clean1: `tools/experiment/oracle_order_run.py` và `tools/experiment/oracle_order_class_nc.py` với `configs/empirical/empirical_oracle_order.yaml`; banknote, breast cancer, cancer, new thyroid: `tools/experiment/oracle_order_multi.py --variants nc_class ddcl_point ddcl_density oracle_easy` với `configs/empirical/empirical_oracle_order_multi.yaml`; report: `tools/report/wandb_oracle_order_report.py` | [Training Order by Model-Based Difficulty: Loss and Accuracy per Dataset](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl/reports/Training-Order-by-Model-Based-Difficulty:-Loss-and-Accuracy-per-Dataset--VmlldzoxODQwOTU1Mw==) | Train loss thấp hơn trên 4/5 dataset và ít dao động hơn |

#### E1. Tương quan Spearman trên dữ liệu thật

Độ khó tham chiếu của một mẫu là trung bình `1 − p(y|x)` của các mạng No Curriculum **không học mẫu đó** (30 seed). Chỉ dataset có balanced accuracy test từ 90% trở lên được đưa vào kết luận.

| Dataset (số mẫu) | DDCL Point | DDCL Density |
|---|--:|--:|
| banknote (1372) | 0,23 | 0,11 |
| breast cancer (569) | 0,07 | 0,07 |
| cancer (457) | 0,34 | 0,24 |
| clean1 (476) | 0,03 | −0,03 |
| new thyroid (215) | 0,12 | 0,02 |

Cả hai điểm DDCL có khoảng tin cậy 95% (bootstrap trên mẫu) chứa 0 trên breast cancer, clean1 và new thyroid. Trên cả 5 dataset, Spearman không vượt quá 0,34.

**Phạm vi của bằng chứng:**

- Không biết p(y|x) thật trên dữ liệu thật; độ khó tham chiếu là ước lượng từ chính họ mô hình đang huấn luyện.
- Banknote gần như được phân loại hoàn hảo, không mẫu nào có độ khó trên 0,5.
- Haberman, Liver và Pima bị loại vì balanced accuracy chỉ 54–67%; trên Haberman và Liver, log loss của mạng (0,95 và 1,15) còn tệ hơn đoán theo tỷ lệ lớp (0,58 và 0,68). Đây chính là kiểu bảng nhỏ, nhiều nhiễu, nên **các kết luận trên chưa được chứng minh cho vùng đó**.

#### E2. Học theo thứ tự độ khó phản hồi từ mô hình

Độ khó của mỗi mẫu train là trung bình `1 − p(nhãn đúng)` từ các mạng No Curriculum không học mẫu đó (10 fold phân tầng chỉ trong tập train, lặp 3 lần). Mẫu được học từ dễ đến khó. SMOTE và SPL tắt, thứ tự batch cố định; No Curriculum ở đây giữ mẫu xếp liền theo lớp.

Mỗi ô: train loss trung bình ở epoch 150–200 / test accuracy (%), trung bình 30 seed.

| Dataset | No Curriculum | DDCL Point | DDCL Density | Độ khó từ mô hình |
|---|--:|--:|--:|--:|
| banknote | **0,00025** / 99,90 | 0,00029 / 99,90 | 0,00036 / 99,90 | 0,00036 / 99,90 |
| breast cancer | 0,0015 / 96,73 | 0,0016 / 96,37 | 0,0016 / 96,55 | **0,0012** / 96,73 |
| cancer | 0,00008 / 95,72 | 0,00009 / 95,65 | 0,00007 / 95,87 | **0,00005** / 95,58 |
| clean1 | 0,039 / 92,22 | 0,014 / 92,01 | 0,0046 / 92,01 | **0,0010** / 92,71 |
| new thyroid | 0,018 / 94,39 | 0,012 / 95,15 | 0,011 / 94,70 | **0,0077** / 94,70 |

- Thứ tự từ mô hình cho train loss cuối thấp nhất trên 4/5 dataset. Trên clean1, thứ tự này gần như không trùng với thứ tự DDCL (Spearman trung bình 0,08 với DDCL Point, −0,01 với DDCL Density).
- Lợi ích tối ưu **không chuyển thành tổng quát hóa**: trong 15 so sánh theo cặp seed về test accuracy với ba thứ tự còn lại, chỉ một khoảng tin cậy 95% không chứa 0 (breast cancer, hơn DDCL Point 0,35 điểm, p = 0,023, chưa hiệu chỉnh so sánh bội).
- Trên clean1, so với No Curriculum có xáo mỗi epoch, thứ tự từ mô hình còn có test loss cao hơn 0,09 (p = 0,031 sau hiệu chỉnh Holm).
- Độ khó từ mô hình cũng nhiễu: trên clean1, tương quan Pearson giữa hai lần ước lượng độc lập chỉ khoảng 0,64. Chi phí là 30 mạng phụ cho mỗi seed.

#### Hướng nghiên cứu tiếp

Bài toán DDCL nhắm tới là bảng nhỏ, nhiều nhiễu, nơi ước lượng mật độ nhiều chiều khó tin cậy và mô hình phụ dễ học theo nhiễu. Vì vậy độ khó từ mô hình ở trên chỉ đóng vai trò **công cụ chẩn đoán**, chưa phải lời giải thay thế. Điểm mới cần giữ được chi phí thấp của DDCL, đồng thời đưa thông tin của lớp khác vào.

Trong tương lai, cần nghiên cứu các phương pháp đánh giá độ khó có khả năng khai thác thông tin liên lớp, đồng thời duy trì tính đơn giản và chi phí tính toán thấp của DDCL. Bên cạnh đó, cần xem xét các cơ chế kết hợp thông tin hình học với độ khó ước lượng từ mô hình một cách có kiểm soát, nhằm tăng độ tin cậy và khả năng thích ứng với dữ liệu nhỏ, nhiều nhiễu. Các hướng tiếp cận này cần được kiểm chứng thực nghiệm để đánh giá hiệu quả đối với chất lượng phân loại.

### 4.2. Hạn chế 2: Self-Paced loại theo cả batch làm giảm độ chọn lọc nhiễu

#### Lập luận

Self-Paced giữ hoặc loại **cả batch** (32 mẫu) theo loss trung bình `L_b < λ`, nên khả năng lọc nhãn nhiễu bị chặn bởi cách các nhãn nhiễu được chia vào batch. Giả định ẩn là nhãn sai dồn vào một số batch. DDCL xếp mẫu theo khoảng cách tới tâm lớp (tính bằng nhãn đã nhiễu) và mật độ, không có gì bảo đảm điều đó.

Lấy ngẫu nhiên một mẫu train: $r$ là tỉ lệ nhiễu của batch chứa nó, $A = 1$ nếu batch đó bị loại, $\rho = \mathbb{E}[r]$ là tỉ lệ nhiễu chung, $q = P(A = 1)$. Độ chọn lọc $S$ ($S = 1$: lọc hoàn hảo; $S = 0$: loại nhiễu và sạch như nhau):

$$S = P(\text{loại}\mid\text{nhiễu}) - P(\text{loại}\mid\text{sạch}) = \frac{\mathrm{Cov}(A,r)}{\rho(1-\rho)}$$

Theo bất đẳng thức Cauchy–Schwarz, với $\sigma_r$ là độ lệch chuẩn của $r$:

$$|S| \le \frac{\sigma_r\sqrt{q(1-q)}}{\rho(1-\rho)} \le \frac{\sigma_r}{2\rho(1-\rho)}$$

- Với cách chia batch cho trước, cận đúng với mọi λ, mọi mô hình, mọi epoch. Chỉnh λ không vượt qua được.
- Nếu nhiễu rải ngẫu nhiên, $\sigma_r \approx \sqrt{\rho(1-\rho)/m}$. Với $m = 32$ và $\rho = 0{,}2$, trần chỉ khoảng 0,22.
- Muốn lọc tốt cần $\sigma_r$ lớn. Đây mới là điều kiện cần: loss còn phải tách được mẫu nhiễu khỏi mẫu sạch quanh λ.

#### Thí nghiệm

| # | Thí nghiệm | Script sinh ra | W&B | Run cho thấy điều gì |
|--:|---|---|---|---|
| F1 | Nhiễu NCAR 0, 10, 20, 30% trên `cancer`, `banknote`, `pima`, `haberman`, `liver`; 3 thứ tự (ngẫu nhiên, SP-DDCL-Density, SP-DDCL-Point) và đối chứng oracle (đẩy mọi mẫu bị lật xuống cuối; không chạy ở 0%) × 30 seed (2.250 run) | `tools/experiment/lambda_filter_run.py` với `configs/empirical/empirical_lambda_filter.yaml`; trần và S: `tools/analysis/lambda_filter_bound.py`; hình: `tools/plot/plot_lambda_selectivity.py`; report: `tools/report/wandb_lambda_filter_report.py` | [Batch-Level Self-Paced Filtering Limits Noise Selectivity](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl/reports/Batch-Level-Self-Paced-Filtering-Limits-Noise-Selectivity--VmlldzoxODQxMTA4Mw==) (tag `lambda_filter`) | Thứ tự ngẫu nhiên gần như không lọc được; DDCL chỉ gom nhiễu ở một số tập; oracle nâng S rõ rệt trên 4/5 tập nhưng `liver` vẫn gần 0. |

Nhiễu 20%, trung bình 30 seed. Trần ở dạng chặt (dùng q đo được), tính ở từng epoch chấm điểm rồi lấy trung bình; không run nào vượt trần.

| Dataset | σ_r ngẫu nhiên | σ_r Density | σ_r Point | Trần S Density | Trần S Point | S ngẫu nhiên | S Density | S Point | S oracle |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cancer | 0,065 | 0,246 | 0,254 | 0,64 | 0,67 | 0,01 | 0,48 | 0,49 | 0,89 |
| banknote | 0,069 | 0,139 | 0,124 | 0,42 | 0,38 | 0,11 | 0,30 | 0,28 | 0,98 |
| pima | 0,067 | 0,100 | 0,091 | 0,21 | 0,17 | 0,01 | 0,12 | 0,09 | 0,57 |
| haberman | 0,066 | 0,106 | 0,086 | 0,23 | 0,08 | 0,01 | 0,16 | 0,03 | 0,52 |
| liver | 0,068 | 0,071 | 0,065 | 0,02 | 0,01 | 0,00 | 0,00 | 0,00 | 0,03 |

- Thứ tự ngẫu nhiên gần như không lọc được.
- DDCL chỉ giúp ở một số tập: `cancer` gom nhiễu mạnh, `liver` không gom hơn ngẫu nhiên. Ngay ở tập tốt nhất, S mới đạt khoảng 0,5.
- Oracle cho thấy gom nhiễu có tác dụng nhưng chưa đủ: `liver` vẫn gần 0.

**Phạm vi của bằng chứng:**

- Chỉ xét nhiễu NCAR, 5 bộ dữ liệu nhị phân, SMOTE tắt, SPL theo ý định của tác giả.
- Hạn chế này nói về khả năng lọc nhiễu, chưa chứng minh nó làm giảm accuracy một cách tổng quát.

#### Hướng nghiên cứu tiếp

Chọn theo từng mẫu thay vì từng batch, ví dụ giữ một phân vị loss nhỏ nhất trong mỗi lớp. Cách này không còn bị trần $\sigma_r$, nhưng vẫn cần loss tách được mẫu nhiễu. Hướng này chưa được thử nghiệm.

### 4.3. Hạn chế bổ sung: bước Self-Paced xóa thứ tự DDCL và ngưỡng $\lambda$ chưa hiệu chỉnh

#### Lập luận

Thuật toán 2 của Dynamic DDCL kết hợp chương trình học tĩnh DDCL với bước tự điều nhịp theo độ lỗi từng batch, nhưng chứa hai điểm gãy lý thuyết độc lập:

1. **Xóa thứ tự DDCL giữa các batch:** tại mỗi epoch, mô hình tính loss trung bình $L_b$ của từng batch trên cùng một bộ trọng số hiện tại, tách tập dễ $E = \{b : L_b < \lambda\}$ và tập khó $H = \{b : L_b \ge \lambda\}$, rồi **sắp xếp lại cả $E$ lẫn $H$ theo $L_b$ tăng dần** trước khi cập nhật trọng số. Khi các giá trị $L_b$ đôi một khác nhau, dãy cập nhật trọng số chỉ phụ thuộc vào tập hợp các batch mà **bất biến hoàn toàn với thứ tự đầu vào từ DDCL ở mọi giá trị $\lambda$**. Thứ tự DDCL chỉ còn tác động gián tiếp thông qua thành phần mẫu nằm trong cùng một batch.
2. **Ngưỡng cứng $\lambda \in [0{,}4;\ 0{,}6]$ không tự co giãn theo bài toán:** với cross-entropy, kỳ vọng loss của một batch dữ liệu mới bị chặn dưới bởi entropy nhiễu nhãn $H(\rho)$ và vượt trần $0{,}6$ khi tỉ lệ nhiễu đối xứng $\rho > 29\%$; đồng thời loss khởi động ở bài toán $K$ lớp tăng theo $\ln K$ và đã vượt $0{,}6$ ngay từ $K = 2$. Khi không có giai đoạn warm-up, tập dễ $E$ rỗng ở epoch đầu dẫn đến đình trệ cập nhật hoặc buộc phải học toàn bộ tập khó.

Năm nhóm thí nghiệm tất định (`float64`, CPU, tắt dropout và xáo trộn) kiểm chứng lần lượt từng vế (tổng cộng 1.560 run). Tags W&B: `demonstration`, `w1_spl_critique`.

| # | Thí nghiệm | Script sinh ra | W&B | Run cho thấy điều gì |
|--:|---|---|---|---|
| TN1 | Bất biến thứ tự batch trên `pima`, `haberman`, `banknote`: 6 mức $\lambda$ (`0.2..1.0`, `schedule`) × 7 điều kiện (`A, A', B, C, D, E1, E2`) × 5 seed (630 run) | `tools/experiment/run_w1_spl_critique.py --config configs/w1_spl_critique.yaml --experiments tn1`; hình: `tools/plot/plot_w1_spl_critique.py`; report: `tools/report/wandb_w1_spl_report.py` | [W1 Self-Paced Learning Critique: Order Invariance and Fixed Threshold Behavior](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl/reports/W1-Self-Paced-Learning-Critique:-Order-Invariance-and-Fixed-Threshold-Behavior--VmlldzoxODQwNTY3Mw==) | Đảo ngược (`B`) hoặc xáo thứ tự batch (`C`) cho sai khác trọng số lớn nhất so với `A` đúng bằng `0.0` trên toàn bộ ngưỡng hợp lệ; đối chứng đổi thành phần batch (`D`) lệch `0.043–0.277` và bỏ sort (`E2 vs E1`) lệch `0.025–0.071`. |
| TN1b | Độ lệch thứ tự giữa tập dễ $E$ (sắp theo loss $L_b < \lambda$) và thứ tự DDCL gốc sau **warm-up 10 epoch** trên 5 dataset (`pima`, `haberman`, `banknote`, `clean1`, `new_thyroid`) × 2 chiến lược (`ddcl_density`, `ddcl_point`) × 5 mức $\lambda$ × 10 seed (500 run) | `tools/experiment/run_w1_spl_critique.py --config configs/w1_spl_critique.yaml --experiments tn1b`; hình `F5`: `tools/plot/plot_w1_spl_critique.py` | Cùng report trên (mục TN1b) | Sau 10 epoch warm-up, thứ tự tập dễ $E$ theo loss lệch mạnh khỏi DDCL gốc — trên `clean1` và `new_thyroid` (`ddcl_density`, `schedule`) thậm chí đảo ngược (`Spearman = −0,51` và `−0,33`, `68,1%` và `63,4%` cặp batch bị đảo), còn `banknote` gần như ngẫu nhiên (`−0,02`, `51,3%` đảo cặp). Mọi 500/500 run vẫn giữ `delta_B_A = 0.0`. |
| TN2 | Hệ quả downstream sau 200 epoch trên `pima` và `haberman`: 4 điều kiện (`A, D, E1, E2`) × 30 seed (240 run) | `tools/experiment/run_w1_spl_critique.py --config configs/w1_spl_critique.yaml --experiments tn2` | Cùng report trên (mục TN2) | Bỏ bước sort (`E1`, `E2`) hoặc chia lại batch ngẫu nhiên (`D`) không làm giảm test accuracy có ý nghĩa thống kê so với `A`; mọi khoảng tin cậy 95% của chênh lệch theo cặp đều chứa 0. |
| TN3 | Ảnh hưởng của nhiễu nhãn đối xứng $\rho \in [0;\ 0{,}4]$ trên dữ liệu tổng hợp 20 chiều (2.000 train, 10.000 held-out, 10 seed, 40 epoch; 70 run) | `tools/experiment/run_w1_spl_critique.py --config configs/w1_spl_critique.yaml --experiments tn3` | Cùng report trên (mục TN3) | Tỉ lệ batch held-out đạt $L_b < 0{,}6$ giảm từ `100,00%` ($\rho = 0$) xuống `1,25%` ($\rho = 0{,}40$), khớp đường sàn Bayes; tại $\rho = 0{,}30$ tập train nhận `44,76%` nhưng held-out chỉ `16,77%` do học thuộc nhãn nhiễu. |
| TN4a, 4b | Ảnh hưởng của số lớp $K \in \{2, 3, 10, 26\}$ (2.340 train, 4.680 held-out, 10 seed) và hành vi cold-start không warm-up dưới hai quy ước `no_update` và `return_zero` (120 run) | `tools/experiment/run_w1_spl_critique.py --config configs/w1_spl_critique.yaml --experiments tn4` | Cùng report trên (mục TN4) | Loss khởi động tăng từ `1,050` ($K = 2$) lên `3,847` ($K = 26$), tỉ lệ nhận batch ở $\lambda = 0{,}6$ giảm từ `99,18%` xuống `0,00%`. Không warm-up: `no_update` đứng ở `0` bước với mọi $K \ge 3$; `return_zero` huấn luyện toàn bộ `74` batch khó ngay epoch 0. |

#### Tóm tắt số liệu chính

**TN1, TN1b và TN2 (Pima, Haberman, Banknote, Clean1, New-Thyroid):**
- TN1: trên toàn bộ 13/18 cấu hình hợp lệ (`|E| > 0` ở mọi seed), `delta_B_A = 0.0` và `delta_C_A = 0.0`, trong khi `delta_D_A` nằm trong khoảng `0.043–0.277` và `delta_E2_E1` trong `0.025–0.071`. Trên `haberman`, các ngưỡng thấp `0.2`, `0.4`, `0.6` và `schedule` đều có ít nhất một seed rơi vào `|E| = 0`.
- TN1b (sau **warm-up 10 epoch**, lịch $\lambda$ `schedule` `0.4 → 0.6`, trung bình 10 seed; `delta_B_A = 0.0` trên 500/500 run):

| Dataset | Chiến lược | Epoch 11 Spearman $\rho$ ($E$) | Epoch 11 Đảo cặp (%) | TB 10 ep Spearman $\rho$ ($E$) | TB 10 ep Đảo cặp (%) |
|---|---|--:|--:|--:|--:|
| clean1 | DDCL-Density | −0,51 | 68,00 | −0,51 | 68,07 |
| clean1 | DDCL-Point | −0,29 | 61,27 | −0,32 | 62,05 |
| new_thyroid | DDCL-Density | −0,56 | 75,93 | −0,33 | 63,38 |
| new_thyroid | DDCL-Point | −0,23 | 59,58 | +0,06 | 49,26 |
| banknote | DDCL-Density | −0,01 | 50,83 | −0,02 | 51,31 |
| banknote | DDCL-Point | +0,20 | 43,08 | +0,16 | 44,50 |
| pima | DDCL-Density | +0,09 | 46,77 | +0,47 | 32,68 |
| pima | DDCL-Point | +0,37 | 35,71 | +0,52 | 30,23 |
| haberman | DDCL-Density | −0,02 | 48,33 | +0,60 | 22,47 |
| haberman | DDCL-Point | +0,17 | 44,44 | +0,61 | 25,93 |

- TN2 (test accuracy %, trung bình 30 seed, so cặp với `A`):

| Dataset | A (chuẩn) | D − A (KTC 95%) | E1 − A (KTC 95%) | E2 − A (KTC 95%) |
|---|--:|--:|--:|--:|
| haberman | 69,25 ± 7,84 | −0,75 [−2,62; +1,11] | 0,00 [−0,71; +0,71] | +0,11 [−0,48; +0,70] |
| pima | 71,86 ± 5,25 | +0,17 [−1,13; +1,48] | −0,39 [−1,17; +0,39] | +0,26 [−0,53; +1,05] |

**TN3 (nhiễu nhãn $\rho$) và TN4 (số lớp $K$):**

| $\rho$ (TN3) | Sàn $H(\rho)$ | Bayes $< 0{,}6$ (%) | Held-out $< 0{,}6$ (%) | Train $< 0{,}6$ (%) |
|--:|--:|--:|--:|--:|
| 0,00 | 0,000 | 100,00 | 100,00 | 100,00 |
| 0,20 | 0,500 | 82,54 | 57,99 | 85,24 |
| 0,30 | 0,611 | 49,51 | 16,77 | 44,76 |
| 0,40 | 0,673 | 2,48 | 1,25 | 16,98 |

| $K$ (TN4) | $\ln K$ | Loss khởi động | Held-out $< 0{,}6$ sau 40 ep (%) | Cold-start `no_update` (bước / acc %) | Cold-start `return_zero` (ep 0 bước / acc %) |
|--:|--:|--:|--:|--:|--:|
| 2 | 0,693 | 1,050 | 99,18 | 480,6 / 71,96 | 74,2 / 92,77 |
| 3 | 1,099 | 1,634 | 90,95 | 0,0 / 34,37 | 74,0 / 88,25 |
| 10 | 2,303 | 2,925 | 5,99 | 0,0 / 10,70 | 74,0 / 69,71 |
| 26 | 3,258 | 3,847 | 0,00 | 0,0 / 3,84 | 74,0 / 52,18 |

**Phạm vi của bằng chứng:**
- TN1 kiểm chứng tính bất biến khi giữ nguyên thành phần từng batch; khi thay đổi cách gom mẫu vào batch (`D`), trọng số có khác nhau nhưng TN2 cho thấy khác biệt hiệu năng trên hai tập thực tế không có ý nghĩa thống kê.
- TN3 và TN4 dùng dữ liệu tổng hợp có kiểm soát (kèm mã băm SHA-256 trong `outputs/w1_spl_critique/synthetic_manifest.json`) để cô lập riêng tác động của $\rho$ và $K$ với cùng kiến trúc MLP 64-32 và tốc độ học.
- Kiểm thử đơn vị cho các bất biến W1 nằm trong `tests/test_w1_spl_critique.py`.

#### Hướng nghiên cứu tiếp

Cần tách rõ hai vai trò thay vì để bước sắp xếp theo loss ghi đè lên prior hình học: sử dụng thứ tự DDCL để mở rộng dần **tập ứng viên** được phép xét theo từng epoch, trong khi phản hồi loss chỉ chọn lọc batch bên trong tập ứng viên đó theo **ngưỡng phân vị thích nghi** thay cho ngưỡng tuyệt đối `0.4–0.6`. Cách tiếp cận này vừa bảo toàn thứ tự prior của DDCL vừa tự co giãn theo số lớp $K$ và mức nhiễu của từng tập dữ liệu.

### 4.4. Ba điểm mạnh của phương pháp

Chi tiết khảo sát tài liệu và đối chiếu đầy đủ nằm trong [`docs/24_FINAL_CRITIQUE_OVERVIEW.md`](docs/24_FINAL_CRITIQUE_OVERVIEW.md).

1. **S1 — Không cần mô hình giáo viên ngoài và tiền xử lý nhẹ:** Khác với các phương pháp Curriculum Learning dựa trên transfer teacher (Weinshall et al., 2018; Hacohen & Weinshall, 2019) đòi hỏi huấn luyện trước một mô hình giáo viên lớn để chấm độ khó, DDCL chỉ tính tâm lớp $O(Nd)$ và chiếu dữ liệu $d$ chiều về khoảng cách một chiều rồi chạy KDE 1D ($O(NG)$ với lưới $G$ cố định), tránh ước lượng mật độ đa chiều và độc lập với họ mô hình. *Bằng chứng tái lập:* toàn bộ 1.800 run mô hình đơn (10 dataset × 6 chiến lược × 30 seed, lớn nhất ISOLET 7.797 mẫu × 617 chiều) chạy gọn trên CPU với chi phí chuẩn bị curriculum rất nhỏ.
2. **S2 — Chia mật độ theo từng lớp và cân bằng cục bộ trong bin:** Khi chấm độ khó toàn cục không phân lớp, lớp thiểu số thường rơi vào vùng mật độ thấp nên bị đẩy ra cuối quá trình học (Soviany et al., 2022; Wang et al., 2022). Thiết kế chia bin riêng trong từng lớp rồi gộp các bin cùng mức độ khó giữa các lớp, kèm tùy chọn SMOTE cục bộ trong bin ít mẫu, đảm bảo mọi lớp đều xuất hiện ngay từ các bin đầu và giảm rủi ro lệch phân phối lớp ở giai đoạn sớm.
3. **S3 — Kết hợp gọn ý tưởng Prior + Feedback và mặt bằng hiệu năng mô hình đơn tái lập ổn định:** Dynamic DDCL triển khai cơ chế kết hợp tri thức dữ liệu ban đầu và phản hồi mô hình theo vòng lặp batch đơn giản, không cần giải bài toán tối ưu song song có biến trọng số từng mẫu như SPCL (Jiang et al., 2015). *Bằng chứng tái lập ([W&B Table 1–2](https://forge.coreweave.com/wandb/dnphat/dynamic-ddcl/reports/Test-accuracy-of-six-training-strategies-on-benchmark-datasets--VmlldzoxODM0NDY0NA)):* trên cả 60 ô (10 dataset × 6 chiến lược, 30 seed mỗi ô), độ lệch tuyệt đối trung bình giữa cài đặt độc lập của nhóm và bài báo là **0,99 điểm %** (trung vị độ lệch tương đối **0,70%**) và **53/60 ô không có khác biệt có ý nghĩa thống kê** sau hiệu chỉnh Holm ($p_{\text{Holm}} \ge 0{,}05$).

---

## 5. Cấu trúc repository

```
ML_Project_DDDCL/
├── configs/                      # Cấu hình thí nghiệm (YAML/JSON)
│   ├── single_model.yaml         #   6 chiến lược trên từng mô hình đơn (Table 1, 2)
│   ├── ensemble.yaml             #   Standard / DDCL Ensemble (Table 3)
│   ├── w1_spl_critique.yaml      #   Thí nghiệm W1: bất biến thứ tự batch và ngưỡng cứng SPL (TN1–TN4)
│   ├── empirical/                #   Thí nghiệm W3: độ khó hình học, oracle order, label noise, pacing, lọc theo batch
│   ├── data_hf.json              #   Dataset Hugging Face: repo, commit, checksum manifest
│   ├── architecture/             #   default.yaml (MLP 64-32), author.yaml (mạng từng dataset của tác giả)
│   └── plot/                     #   Cấu hình vẽ: error_loss, confusion_matrix, loss_order/, loss_author_arch/
├── src/dddcl/                    # Cài đặt độc lập của nhóm (gói Python `dddcl`)
│   ├── data/                     #   Tải từ HF + kiểm tra checksum (hf.py), split (splits.py),
│   │                             #   chuẩn hóa (preprocess.py), đọc file ensemble của tác giả (author_files.py)
│   ├── curriculum/               #   Đóng góp cốt lõi: tâm lớp và khoảng cách (geometry.py), KDE và bin
│   │                             #   (partition.py), SMOTE trong bin (resample.py), DDCL-Point/Density (scoring.py)
│   ├── training/                 #   Vòng lặp huấn luyện và SPL (loop.py), lịch λ (pace.py), checkpoint
│   ├── models/                   #   MLP PyTorch (mlp.py), đọc file kiến trúc (architecture.py)
│   ├── ensemble/                 #   Bỏ phiếu, xử lý hòa, Standard Ensemble (voting.py), kiểm tra config (config.py)
│   ├── runner.py                 #   Thực thi một run: dữ liệu → curriculum → huấn luyện → đánh giá → lưu
│   ├── tracking.py               #   Ghi W&B, tag và tên run
│   ├── metrics.py, errors.py     #   Metric đánh giá; lỗi cấu hình
│   ├── reporting/                #   Gom kết quả các run
│   └── cli.py                    #   `python -m dddcl.cli doctor | data-check | make-splits | run`
├── tools/                        # Script chạy và phân tích
│   ├── run/                      #   Script chạy chính
│   ├── experiment/               #   Thí nghiệm phân tích độ lệch
│   ├── analysis/                 #   Tổng hợp kết quả thành bảng, kiểm định, so sánh với paper
│   ├── plot/                     #   Vẽ biểu đồ loss, ma trận nhầm lẫn
│   ├── report/                   #   Ảnh Table theo bố cục paper
│   ├── wandb/                    #   Đẩy run offline lên W&B, cập nhật summary
│   ├── data/                     #   Dựng, kiểm tra và công bố bản dataset trên Hugging Face
│   └── ci_check.py               #   Kiểm tra cú pháp Python và định dạng cấu hình YAML/JSON
├── notebooks/                    # Minh họa các bước
├── tests/                        # Kiểm thử pytest cho dữ liệu, curriculum, SPL, ensemble, config, tracking
├── docs/                         # Tài liệu
├── pyproject.toml                # Khai báo gói `dddcl` và dependency
├── requirements.in / .txt        # Dependency trực tiếp / bản lock có hash
├── .python-version               # 3.11.9
└── .env.example                  # Mẫu biến môi trường (W&B, HF)
```

