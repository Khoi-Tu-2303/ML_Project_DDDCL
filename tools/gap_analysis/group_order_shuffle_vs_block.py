"""No Curriculum của nhóm: thứ tự Shuffle vs Class Block (cùng split/khởi tạo/số bước, chỉ khác thứ tự dữ liệu).

Trả lời: xếp dữ liệu theo từng lớp rồi chia batch thì baseline No Curriculum thay đổi thế nào?
Tính, ghép cặp theo seed (Δ = Class Block - Shuffle), cho từng dataset:
  1. độ thuần lớp của batch (bằng đúng code pipeline: prepare_processed_split + create_curriculum_batches)
  2. train loss cuối, test accuracy / balanced accuracy / test loss, val loss cuối, biến động val accuracy
     giữa các epoch 101-200; Wilcoxon ghép cặp; số seed Class Block >, <, = Shuffle
  3. đối chứng: DDCL point không đổi giữa hai thư mục (code bỏ qua class_blocks với Point)
  4. khoảng cách No Curriculum - DDCL point ở hai thứ tự
  5. recall theo lớp (lớp đầu / lớp cuối)
  6. đuôi bất ổn (seed có loss cuối vọt lên so với trung vị của dataset, thực tế chỉ ISOLET): trung vị so với trung bình

Dùng (từ gốc ML_Project_DDDCL, môi trường .venv của dự án vì cần torch/dddcl/scipy):
  .venv/Scripts/python.exe tools/gap_analysis/group_order_shuffle_vs_block.py
  .venv/Scripts/python.exe tools/gap_analysis/group_order_shuffle_vs_block.py --out outputs/gap_analysis --seeds 30
Đầu vào : outputs/single_model/<ds>_<strategy>_s<seed>/{metrics.json,trace.jsonl}            (Shuffle)
          outputs/runs_final_class_blocks/<ds>_<strategy>_s<seed>/{metrics.json,trace.jsonl}  (Class Block)
          outputs/splits/paper_interpretation_clean_v1/<ds>/seed_<s>.json, hf_release/ (tính độ thuần lớp)
Đầu ra  : <out>/group_order_summary.txt    các bảng đọc được (cũng in ra màn hình)
          <out>/group_order_by_dataset.csv một dòng mỗi dataset: mọi số trung bình, Δ, p
          <out>/group_order_per_seed.csv   một dòng mỗi (dataset, thứ tự, seed): số liệu thô để kiểm tra lại
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

DATASETS = ["haberman", "pima", "liver", "clean1", "new_thyroid", "cancer", "banknote",
            "breast_cancer_diagnostic", "optical_digits", "isolet"]
ORDERS = {"shuffle": ROOT / "outputs/single_model", "block": ROOT / "outputs/runs_final_class_blocks"}
TRAIN_ORDER = {"shuffle": "split", "block": "class_blocks"}   # tham số train_order của pipeline
PROTOCOL = "paper_interpretation_clean_v1"
SPIKE_ABS, SPIKE_REL = 0.01, 20.0   # seed "đột biến" nếu loss cuối > max(SPIKE_ABS, SPIKE_REL x trung vị loss cuối của cùng dataset/thứ tự)


# ----------------------------------------------------------------------------- đọc dữ liệu
def read_metrics(d: Path, ds: str, strat: str, seed: int) -> dict:
    return json.loads((d / f"{ds}_{strat}_s{seed}" / "metrics.json").read_text(encoding="utf-8"))


def read_trace(d: Path, ds: str, strat: str, seed: int) -> list[dict]:
    p = d / f"{ds}_{strat}_s{seed}" / "trace.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def batch_purity(ds: str, order: str, seed: int, bundle_cache: dict) -> tuple[float, float, int, int]:
    """(độ thuần lớp TB, tỉ lệ batch một lớp, số batch, n_train) của No Curriculum theo đúng pipeline nhóm."""
    from dddcl.data.preprocess import prepare_processed_split
    from dddcl.data.splits import load_split
    from dddcl.runner import get_dataset_bundle_smart, prepare_curriculum_for_run
    from dddcl.training.loop import create_curriculum_batches

    if ds not in bundle_cache:
        bundle_cache[ds] = get_dataset_bundle_smart(ds, {"data_config": "configs/data_hf.json"}, release_dir=ROOT / "hf_release")
    bundle = bundle_cache[ds]
    split = load_split(ROOT / f"outputs/splits/{PROTOCOL}/{ds}/seed_{seed}.json", bundle=bundle)
    pr = prepare_processed_split(bundle, split, train_order=TRAIN_ORDER[order])
    cr, X, y, ids = prepare_curriculum_for_run(pr.X_train_scaled, pr.X_train_raw, pr.y_train, pr.train_ids, ds,
                                               "no_curriculum", seed, "none", keep_input_order=(order == "block"))
    batches = create_curriculum_batches(X, y, ids, cr, 32)
    ys = [np.asarray(b.y).astype(int) for b in batches]
    pur = [np.bincount(v).max() / len(v) for v in ys]
    single = [len(set(v.tolist())) == 1 for v in ys]
    return float(np.mean(pur)), float(np.mean(single)), len(batches), int(len(y))


def paired(a, b) -> tuple[float, float]:
    """(mean Δ = b - a, p Wilcoxon ghép cặp)."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if np.allclose(d, 0):
        return 0.0, 1.0
    try:
        return float(d.mean()), float(wilcoxon(d).pvalue)
    except ValueError:
        return float(d.mean()), 1.0


def fp(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ----------------------------------------------------------------------------- thu thập
def collect(seeds: list[int]):
    per_seed: list[dict] = []
    bundle_cache: dict = {}
    for ds in DATASETS:
        for order, d in ORDERS.items():
            for s in seeds:
                m = read_metrics(d, ds, "no_curriculum", s)
                tr = read_trace(d, ds, "no_curriculum", s)
                va = np.array([r["val_accuracy"] for r in tr])[100:]
                with redirect_stdout(io.StringIO()):   # thư viện có thể in log khi nạp dữ liệu
                    pur, single, nb, ntr = batch_purity(ds, order, s, bundle_cache)
                rec = m["test_per_class_recall"]
                keys = sorted(rec, key=int)
                per_seed.append(dict(
                    dataset=ds, order=order, seed=s, n_train=ntr, n_batches=nb,
                    batch_purity=pur, single_class_batch_frac=single,
                    train_loss_last=m["last_epoch_train_loss"], val_loss_last=tr[-1]["val_loss"],
                    test_loss=m["test_loss"], test_accuracy=m["test_accuracy"],
                    test_balanced_accuracy=m["test_balanced_accuracy"],
                    val_acc_fluctuation_ep101_200=float(np.abs(np.diff(va)).mean()),
                    recall_first_class=rec[keys[0]], recall_last_class=rec[keys[-1]],
                    point_test_accuracy=read_metrics(d, ds, "ddcl_point", s)["test_accuracy"],
                    point_train_loss_last=read_metrics(d, ds, "ddcl_point", s)["last_epoch_train_loss"],
                ))
    return per_seed


def col(rows, ds, order, key):
    return np.array([r[key] for r in rows if r["dataset"] == ds and r["order"] == order], dtype=float)


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for ds in DATASETS:
        g = lambda o, k: col(rows, ds, o, k)
        r = dict(dataset=ds, n_seeds=len(g("shuffle", "seed")), n_train=int(g("shuffle", "n_train")[0]), n_batches=int(g("shuffle", "n_batches")[0]))
        for o in ORDERS:
            r[f"purity_{o}"] = g(o, "batch_purity").mean()
            r[f"single_class_frac_{o}"] = g(o, "single_class_batch_frac").mean()
            r[f"recall_first_{o}"] = np.nanmean(g(o, "recall_first_class"))
            r[f"recall_last_{o}"] = np.nanmean(g(o, "recall_last_class"))
            r[f"point_acc_{o}"] = g(o, "point_test_accuracy").mean()
        for k in ["train_loss_last", "val_loss_last", "test_loss", "test_accuracy", "test_balanced_accuracy", "val_acc_fluctuation_ep101_200"]:
            a, b = g("shuffle", k), g("block", k)
            r[f"{k}_shuffle"], r[f"{k}_block"] = a.mean(), b.mean()
            r[f"{k}_delta"], r[f"{k}_p"] = paired(a, b)
        a, b = g("shuffle", "test_accuracy"), g("block", "test_accuracy")
        r["acc_seeds_block_gt"], r["acc_seeds_block_lt"], r["acc_seeds_equal"] = int((b > a).sum()), int((b < a).sum()), int((b == a).sum())
        r["train_loss_median_shuffle"], r["train_loss_median_block"] = np.median(g("shuffle", "train_loss_last")), np.median(g("block", "train_loss_last"))
        r["test_acc_median_shuffle"], r["test_acc_median_block"] = np.median(a), np.median(b)
        lb = g("block", "train_loss_last")
        thr = max(SPIKE_ABS, SPIKE_REL * float(np.median(lb)))
        spike = lb > thr
        r["spike_threshold_block"] = thr
        r["block_seeds_loss_spike"] = int(spike.sum())
        r["block_acc_spike_seeds"] = b[spike].mean() if spike.any() else float("nan")
        r["block_acc_nonspike_seeds"] = b[~spike].mean() if (~spike).any() else float("nan")
        pa, pb = g("shuffle", "point_test_accuracy"), g("block", "point_test_accuracy")
        r["point_max_abs_dacc"] = float(np.abs(pa - pb).max())
        r["point_max_abs_dloss"] = float(np.abs(g("shuffle", "point_train_loss_last") - g("block", "point_train_loss_last")).max())
        r["gap_nocl_minus_point_shuffle"] = (a - pa).mean()
        r["gap_nocl_minus_point_block"] = (b - pb).mean()
        out.append(r)
    return out


# ----------------------------------------------------------------------------- báo cáo
def report(S: list[dict], seeds: list[int]) -> str:
    L: list[str] = []
    w = L.append
    w(f"No Curriculum (pipeline nhóm): Shuffle ({ORDERS['shuffle'].relative_to(ROOT)}) vs Class Block ({ORDERS['block'].relative_to(ROOT)})")
    w(f"{len(seeds)} seed (ghép cặp theo seed), 200 epoch, batch 32. Δ = Class Block - Shuffle. p = Wilcoxon ghép cặp (chưa hiệu chỉnh đa tập).\n")

    w("=== 1) Độ thuần lớp của batch (TB các batch; thuần = tỉ lệ lớp đa số trong batch) ===")
    w(f"{'dataset':26s}{'n_train':>8s}{'#batch':>7s} | {'thuần Shuffle':>13s} {'thuần Block':>12s} | {'%batch 1 lớp: Shuffle':>22s} {'Block':>7s}")
    for r in S:
        w(f"{r['dataset']:26s}{r['n_train']:8d}{r['n_batches']:7d} | {r['purity_shuffle']:13.3f} {r['purity_block']:12.3f} | "
          f"{100*r['single_class_frac_shuffle']:22.1f} {100*r['single_class_frac_block']:7.1f}")

    w("\n=== 2) Train loss cuối (online loss) ===")
    w(f"{'dataset':26s} | {'Shuffle':>8s} {'Block':>8s} {'Δ':>8s} {'p':>7s} | {'trung vị Shuf':>13s} {'trung vị Blk':>12s}")
    for r in S:
        w(f"{r['dataset']:26s} | {r['train_loss_last_shuffle']:8.4f} {r['train_loss_last_block']:8.4f} {r['train_loss_last_delta']:+8.4f} {fp(r['train_loss_last_p']):>7s} | "
          f"{r['train_loss_median_shuffle']:13.2e} {r['train_loss_median_block']:12.2e}")

    w("\n=== 3) Test accuracy / balanced accuracy / test loss ===")
    w(f"{'dataset':26s} | {'acc Shuf':>8s} {'acc Blk':>8s} {'Δ(pp)':>7s} {'p':>7s} | {'Blk>':>4s} {'Blk<':>4s} {'=':>3s} | {'bacc Δ(pp)':>10s} | {'test_loss Shuf':>14s} {'Blk':>7s} {'p':>7s}")
    for r in S:
        w(f"{r['dataset']:26s} | {100*r['test_accuracy_shuffle']:8.2f} {100*r['test_accuracy_block']:8.2f} {100*r['test_accuracy_delta']:+7.2f} {fp(r['test_accuracy_p']):>7s} | "
          f"{r['acc_seeds_block_gt']:4d} {r['acc_seeds_block_lt']:4d} {r['acc_seeds_equal']:3d} | {100*r['test_balanced_accuracy_delta']:+10.2f} | "
          f"{r['test_loss_shuffle']:14.4f} {r['test_loss_block']:7.4f} {fp(r['test_loss_p']):>7s}")

    w("\n=== 4) Biến động val accuracy giữa các epoch 101-200 (TB |Δ val_acc| mỗi epoch) và val loss cuối ===")
    w(f"{'dataset':26s} | {'fluct Shuf':>10s} {'fluct Blk':>10s} {'x':>5s} | {'val_loss Shuf':>13s} {'Blk':>7s}")
    for r in S:
        a, b = r["val_acc_fluctuation_ep101_200_shuffle"], r["val_acc_fluctuation_ep101_200_block"]
        w(f"{r['dataset']:26s} | {a:10.4f} {b:10.4f} {(b/a if a > 0 else float('nan')):5.1f} | {r['val_loss_last_shuffle']:13.4f} {r['val_loss_last_block']:7.4f}")

    w("\n=== 5) Đối chứng: DDCL point có đổi giữa hai thư mục không? (code bỏ qua class_blocks với Point) ===")
    for r in S:
        w(f"{r['dataset']:26s} max|Δ test_acc|={r['point_max_abs_dacc']:.4f}  max|Δ train_loss|={r['point_max_abs_dloss']:.2e}")

    w("\n=== 6) Khoảng cách No Curriculum - DDCL point (test accuracy, pp; TB seed) ===")
    for r in S:
        w(f"{r['dataset']:26s} Shuffle: NoCL {100*r['test_accuracy_shuffle']:6.2f} Point {100*r['point_acc_shuffle']:6.2f} gap {100*r['gap_nocl_minus_point_shuffle']:+5.2f} | "
          f"Block: NoCL {100*r['test_accuracy_block']:6.2f} Point {100*r['point_acc_block']:6.2f} gap {100*r['gap_nocl_minus_point_block']:+5.2f}")

    w("\n=== 7) Recall theo lớp, No Curriculum (%; lớp đầu = nhãn nhỏ nhất, lớp cuối = nhãn lớn nhất) ===")
    for r in S:
        f = lambda o: f"lớp đầu {100*r[f'recall_first_{o}']:5.1f} / lớp cuối {100*r[f'recall_last_{o}']:5.1f}"
        w(f"{r['dataset']:26s} Shuffle: {f('shuffle')} | Block: {f('block')}")

    w(f"\n=== 8) Đuôi bất ổn ở Class Block: seed có train loss cuối > max({SPIKE_ABS}, {SPIKE_REL:g} x trung vị của dataset) ===")
    w(f"{'dataset':26s} | {'ngưỡng':>9s} {'#seed spike':>11s} {'acc seed spike':>14s} {'acc seed còn lại':>16s} | {'acc trung vị Shuf':>17s} {'Blk':>6s}")
    for r in S:
        sp = "-" if r["block_seeds_loss_spike"] == 0 else f"{100*r['block_acc_spike_seeds']:.2f}"
        w(f"{r['dataset']:26s} | {r['spike_threshold_block']:9.4f} {r['block_seeds_loss_spike']:11d} {sp:>14s} {100*r['block_acc_nonspike_seeds']:16.2f} | "
          f"{100*r['test_acc_median_shuffle']:17.2f} {100*r['test_acc_median_block']:6.2f}")
    return "\n".join(L) + "\n"


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        for r in rows:
            wtr.writerow({k: (f"{v:.8g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "gap_analysis"), help="thư mục ghi kết quả")
    ap.add_argument("--seeds", type=int, default=30, help="số seed (0..n-1)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    seeds = list(range(a.seeds))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    per_seed = collect(seeds)
    summary = summarize(per_seed)
    text = report(summary, seeds)
    (out / "group_order_summary.txt").write_text(text, encoding="utf-8")
    write_csv(out / "group_order_by_dataset.csv", summary)
    write_csv(out / "group_order_per_seed.csv", per_seed)
    print(text)
    print(f"[saved] {out / 'group_order_summary.txt'}\n[saved] {out / 'group_order_by_dataset.csv'}\n[saved] {out / 'group_order_per_seed.csv'}")


if __name__ == "__main__":
    main()
