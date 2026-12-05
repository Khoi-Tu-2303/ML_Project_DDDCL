"""Haberman 3D: tâm lớp và độ khó của từng mẫu train theo ddcl_point và ddcl_density.

Dùng:  python tools/plot/plot_haberman_3d_difficulty.py                    # seed 0, lưu PNG
       python tools/plot/plot_haberman_3d_difficulty.py --seed 3
       python tools/plot/plot_haberman_3d_difficulty.py --show             # cửa sổ xoay được
Đầu vào : hf_release/, configs/empirical/single_model_empirical_ddcl.yaml (bins, smote, split, train_order).
          Chạy từ thư mục gốc repo. Split được đọc từ outputs/splits (tự sinh nếu chưa có).
Đầu ra  : outputs/figures/pca_small/haberman_3d_difficulty_s<seed>.png

Mỗi lớp một màu; độ đậm (alpha) là vị trí trong thứ tự học do chính pipeline sinh ra
(nhạt = học đầu tiên/dễ nhất, đậm = học cuối/khó nhất).
Hình tròn = lớp 0, tam giác = lớp 1, dấu x = mẫu SMOTE; ngôi sao = tâm lớp (trung bình đặc trưng
gốc của các mẫu train thật). Tỉ lệ ba trục đúng theo đơn vị gốc để khoảng cách nhìn thấy không bị méo.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import yaml
from matplotlib.colors import to_rgba

from dddcl.curriculum.geometry import compute_geometry
from dddcl.data.hf import load_dataset_from_release
from dddcl.data.preprocess import prepare_processed_split
from dddcl.data.splits import get_or_create_split, resolve_split_spec
from dddcl.runner import prepare_curriculum_for_run, resolve_bins_settings, resolve_smote_settings

CONFIG = Path("configs/empirical/single_model_empirical_ddcl.yaml")
OUT_DIR = Path("outputs/figures/pca_small")
# (strategy, khóa trong train_order)
STRATEGIES = [("ddcl_point", "curriculum_point"), ("ddcl_density", "curriculum_density")]
VIEWS = [(22, -60, "nhìn nghiêng"), (0, -90, "nhìn ngang (age, số hạch)")]
CLASS_MARKERS = ["o", "^"]
CLASS_COLORS = ["#1565d8", "#e8590c", "#00875a"]
ALPHA_EASY, ALPHA_HARD = 0.12, 1.0
INK, INK2 = "#0b0b0b", "#52514e"


def difficulty_colors(color: str, rank: np.ndarray) -> np.ndarray:
    """Mảng RGBA cùng một màu, alpha tăng tuyến tính theo vị trí học (dễ nhạt, khó đậm).

    Tham số:
        color: màu của lớp.
        rank: vị trí học trong [0, 1].
    Trả về:
        Mảng (n, 4).
    """
    rgba = np.tile(to_rgba(color), (len(rank), 1))
    rgba[:, 3] = ALPHA_EASY + (ALPHA_HARD - ALPHA_EASY) * rank
    return rgba


def add_alpha_key(fig, rect: tuple, n_classes: int) -> None:
    """Thêm chú giải: mỗi lớp một dải màu đi từ dễ (nhạt) đến khó (đậm).

    Tham số:
        fig: hình cần thêm.
        rect: (trái, dưới, rộng, cao) theo tọa độ hình.
        n_classes: số dải.
    """
    ax = fig.add_axes(rect)
    ramp = np.linspace(0, 1, 256)
    image = np.stack([difficulty_colors(CLASS_COLORS[c], ramp) for c in range(n_classes)])
    ax.imshow(image, aspect="auto", extent=(0, 1, n_classes - 0.5, -0.5), interpolation="nearest")
    ax.set_yticks(range(n_classes), [f"lớp {c}" for c in range(n_classes)])
    ax.set_xticks([0, 1], ["dễ (học đầu)", "khó (học cuối)"])
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def curriculum_data(strategy: str, order_key: str, config: dict, processed) -> dict:
    """Chạy đúng pipeline curriculum của repo cho một chiến lược.

    Tham số:
        strategy: ddcl_point hoặc ddcl_density.
        order_key: khóa tương ứng trong `train_order` của config.
        config: nội dung file YAML.
        processed: ProcessedSplit của (dataset, seed).
    Trả về:
        dict gồm X (đặc trưng gốc, kể cả mẫu SMOTE), y, rank (0..1), synthetic, bins.
    """
    n_levels, grid_points = resolve_bins_settings(config.get("bins"))
    order = (config.get("train_order") or {}).get(order_key, "default")
    # Truyền đặc trưng gốc làm "processed" và scale=None để ma trận trả về nằm trong không gian gốc
    result, X, y, ids = prepare_curriculum_for_run(
        processed_train_X=processed.X_train_raw, raw_train_X=processed.X_train_raw,
        train_y=processed.y_train, train_ids=processed.train_ids, dataset_id=processed.dataset_id,
        strategy=strategy, seed=processed.split_seed, train_order=order,
        train_file_pos=processed.train_file_pos, n_levels=n_levels, kde_grid_points=grid_points,
        smote_settings=resolve_smote_settings(config), scale=None,
    )
    position = {sid: i for i, sid in enumerate(result.ordered_train_ids)}
    rank = np.array([position[sid] for sid in ids]) / (len(ids) - 1)
    return {"X": X, "y": y, "rank": rank,
            "synthetic": np.arange(len(y)) >= len(processed.y_train),
            "bins": np.array([result.group_ids[sid] for sid in ids])}


def print_summary(strategy: str, data: dict) -> None:
    """In thứ hạng độ khó trung bình theo lớp và, với từng bin, số mẫu và vị trí trung bình."""
    y, rank, bins, syn = data["y"], data["rank"], data["bins"], data["synthetic"]
    print(f"\n== {strategy}: {len(y)} mẫu train ({syn.sum()} mẫu SMOTE)")
    for c in np.unique(y):
        real = (y == c) & ~syn
        first = np.mean(y[np.argsort(rank)][: len(y) // 3] == c)
        print(f"  lớp {c}: vị trí trung bình (mẫu thật) {rank[real].mean():.2f}; "
              f"chiếm {first:.0%} của 1/3 đầu thứ tự học")
    for b in np.unique(bins):
        m = bins == b
        print(f"  bin {b}: thật {np.sum(m & ~syn):3d}, SMOTE {np.sum(m & syn):3d}, "
              f"lớp 0/1 = {np.sum(m & (y == 0))}/{np.sum(m & (y == 1))}, vị trí trung bình {rank[m].mean():.2f}")


def plot_panel(ax, data: dict, centroids: dict, elev: float, azim: float, title: str) -> None:
    """Vẽ một ô 3D: mỗi lớp một màu, alpha theo vị trí học, tâm lớp là ngôi sao."""
    X, y, rank, syn = data["X"], data["y"], data["rank"], data["synthetic"]
    for c, marker in enumerate(CLASS_MARKERS):
        for synthetic in (False, True):
            m = (y == c) & (syn == synthetic)
            if not m.any():
                continue
            style = {"marker": "x", "linewidths": 0.9} if synthetic else {"marker": marker, "linewidths": 0}
            label = f"SMOTE, lớp {c}" if synthetic else f"lớp {c} (thật)"
            ax.scatter(X[m, 0], X[m, 1], X[m, 2], c=difficulty_colors(CLASS_COLORS[c], rank[m]),
                       s=26, depthshade=False, label=label, **style)
    ax.computed_zorder = False  # để ngôi sao luôn nằm trên các điểm
    for c, mu in centroids.items():
        # Đường dóng xuống đáy để định vị tâm trong không gian 3D
        ax.plot([mu[0]] * 2, [mu[1]] * 2, [0, mu[2]], color=CLASS_COLORS[c], linewidth=1, linestyle="--")
        ax.scatter(*mu, marker="*", s=420, color=CLASS_COLORS[c], edgecolors="black", linewidths=1.2,
                   depthshade=False, label=f"tâm lớp {c}", zorder=10)
    ranges = np.ptp(X, axis=0)
    ax.set_box_aspect(ranges)
    ax.set_xlabel("age", color=INK2)
    ax.set_ylabel("operation_year", color=INK2)
    ax.set_zlabel("positive_axillary_nodes", color=INK2)
    ax.tick_params(colors=INK2, labelsize=7)
    ax.view_init(elev=elev, azim=azim)
    if elev == 0:
        ax.set_proj_type("ortho")
        ax.set_yticks([])
        ax.set_ylabel("")
    ax.set_title(title, color=INK, fontsize=11)


def main() -> None:
    """Dựng curriculum cho hai chiến lược, in tóm tắt và vẽ hình."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="seed của split (và SMOTE)")
    parser.add_argument("--show", action="store_true", help="mở cửa sổ xoay được thay vì lưu PNG")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    bundle = load_dataset_from_release(Path("hf_release"), "haberman")
    split = get_or_create_split(bundle, args.seed, resolve_split_spec(config.get("split")), Path("outputs/splits"))
    processed = prepare_processed_split(bundle, split)
    centroids = compute_geometry(processed.X_train_raw, processed.y_train).centroids
    for c, mu in centroids.items():
        print(f"tâm lớp {c}:", dict(zip(bundle.feature_columns, mu.round(2).tolist())))

    views = VIEWS[:1] if args.show else VIEWS
    fig = plt.figure(figsize=(15, 7 * len(views)))
    for col, (strategy, order_key) in enumerate(STRATEGIES):
        data = curriculum_data(strategy, order_key, config, processed)
        print_summary(strategy, data)
        for row, (elev, azim, view_name) in enumerate(views):
            ax = fig.add_subplot(len(views), 2, row * 2 + col + 1, projection="3d")
            plot_panel(ax, data, centroids, elev, azim, f"{strategy}: {view_name}")

    fig.subplots_adjust(left=0.01, right=0.9, bottom=0.08, top=0.93, wspace=0.05, hspace=0.05)
    add_alpha_key(fig, (0.80, 0.055, 0.15, 0.035), len(centroids))
    handles, labels = ax.get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="lower center", ncols=len(labels), frameon=False, fontsize=9)
    for handle, label in zip(legend.legend_handles, labels):
        if not label.startswith("tâm"):
            handle.set_alpha(1.0)
    fig.suptitle(f"haberman, tập train seed {args.seed}: tâm lớp và độ khó theo DDCL", color=INK, fontsize=13)

    if args.show:
        plt.show()
    else:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / f"haberman_3d_difficulty_s{args.seed}.png"
        fig.savefig(path, dpi=140, facecolor="white")
        print("\nĐã lưu:", path)


if __name__ == "__main__":
    main()
