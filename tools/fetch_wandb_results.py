"""Fetch experimental results, metrics, and artifacts from Weights & Biases (W&B).

Usage:
    # 1. Preview runs and export summary metrics to CSV and JSON:
    python tools/fetch_wandb_results.py --project dynamic-ddcl

    # 2. Specify entity (username or team name) if different from default:
    python tools/fetch_wandb_results.py --entity my-team --project dynamic-ddcl

    # 3. Download run files (metrics.json, trace.jsonl, predictions.csv) to local folder:
    python tools/fetch_wandb_results.py --project dynamic-ddcl --download-files --out-dir outputs/runs_from_wandb

    # 4. Filter by dataset or tag:
    python tools/fetch_wandb_results.py --project dynamic-ddcl --dataset clean1

The API key is automatically loaded from:
  1. The `WANDB_API_KEY` environment variable.
  2. The `.env` file in the current project or parent folder.
  3. A previous `wandb login`.
(API keys are never printed or logged).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def read_env_key(env_file: Path, name: str = "WANDB_API_KEY") -> Optional[str]:
    """Read API key from .env file without printing or leaking."""
    if not env_file.is_file():
        return None
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip() == name:
            value = value.strip().strip('"').strip("'")
            return value or None
    return None


def setup_wandb_auth() -> bool:
    """Ensure WANDB_API_KEY is available in os.environ if present in .env or netrc."""
    if os.environ.get("WANDB_API_KEY"):
        return True

    # Search for .env in current directory and parents
    curr = Path.cwd()
    candidates = [curr / ".env", curr.parent / ".env", curr / "../.env"]
    for cand in candidates:
        key = read_env_key(cand.resolve())
        if key:
            os.environ["WANDB_API_KEY"] = key
            return True

    # Check for netrc
    home = Path.home()
    for name in ("_netrc", ".netrc"):
        p = home / name
        if p.is_file() and "api.wandb.ai" in p.read_text(encoding="utf-8", errors="ignore"):
            return True

    return False


def flatten_dict(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """Recursively flatten nested dictionary for clean CSV columns."""
    flat: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(flatten_dict(v, prefix=f"{key}."))
        else:
            flat[key] = v
    return flat


def fetch_wandb_runs(
    project: str,
    entity: Optional[str] = None,
    dataset_filter: Optional[str] = None,
    tag_filter: Optional[str] = None,
    download_files: bool = False,
    out_dir: Optional[Path] = None,
    out_csv: Optional[Path] = None,
    out_json: Optional[Path] = None,
) -> pd.DataFrame:
    """Query runs from W&B, collect config and summary, and optionally download files."""
    import wandb

    if not setup_wandb_auth():
        print("[-] Lỗi: Không tìm thấy WANDB_API_KEY!")
        print("    Vui lòng thiết lập bằng một trong các cách sau trên máy cục bộ:")
        print("    1. Tạo file `.env` chứa dòng: WANDB_API_KEY=your_key_here")
        print("    2. Hoặc chạy lệnh trong terminal: wandb login")
        print("    (Lưu ý: Không gửi token/key qua khung chat).")
        sys.exit(1)

    api = wandb.Api()
    owner = entity or api.default_entity
    full_path = f"{owner}/{project}" if owner else project

    print(f"[*] Đang kết nối W&B API tới dự án: {full_path} ...")
    try:
        runs = api.runs(full_path)
    except Exception as exc:
        print(f"[-] Không thể truy cập dự án '{full_path}': {type(exc).__name__}: {exc}")
        print("    Kiểm tra lại tên entity (--entity) hoặc tên project (--project).")
        sys.exit(1)

    records: List[Dict[str, Any]] = []
    total_found = 0
    matched = 0

    if download_files and out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Đang tải dữ liệu từ các runs...", flush=True)
    for run in runs:
        total_found += 1
        if total_found % 50 == 0:
            print(f"    - Đã quét {total_found} runs...", flush=True)
        tags = list(run.tags or [])
        cfg = dict(run.config or {})
        summary = dict(run.summary._json_dict or {})

        dataset_id = cfg.get("dataset_id") or summary.get("dataset_id")
        strategy = cfg.get("strategy") or summary.get("strategy")
        seed = cfg.get("seed") or summary.get("seed")

        # Filters
        if dataset_filter and dataset_id != dataset_filter and dataset_filter not in tags:
            continue
        if tag_filter and tag_filter not in tags:
            continue

        matched += 1

        record: Dict[str, Any] = {
            "run_id": run.id,
            "name": run.name,
            "state": run.state,
            "url": run.url,
            "created_at": run.created_at,
            "dataset_id": dataset_id,
            "strategy": strategy,
            "seed": seed,
            "tags": ", ".join(tags),
            "test_accuracy": summary.get("test_accuracy"),
            "test_macro_f1": summary.get("test_macro_f1"),
            "test_balanced_accuracy": summary.get("test_balanced_accuracy"),
            "test_loss": summary.get("test_loss"),
            "duration_seconds": summary.get("duration_seconds"),
        }

        # Include flattened config & summary
        for k, v in cfg.items():
            if k not in record and not isinstance(v, (dict, list)):
                record[f"config_{k}"] = v

        for k, v in summary.items():
            if k not in record and not isinstance(v, (dict, list)):
                record[f"summary_{k}"] = v

        records.append(record)

        # Download files if requested
        if download_files and out_dir:
            run_folder = out_dir / (run.id or run.name)
            run_folder.mkdir(parents=True, exist_ok=True)
            for f in run.files():
                if f.name in ["metrics.json", "trace.jsonl", "predictions.csv", "resolved_config.json", "status.json"]:
                    try:
                        f.download(root=str(run_folder), replace=True)
                    except Exception as e:
                        print(f"    [!] Không tải được {f.name} từ run {run.id}: {e}")

    df = pd.DataFrame(records)
    print("=" * 65)
    print(f"[+] KẾT QUẢ TRUY VẤN W&B:")
    print(f"    - Tổng số run trong project: {total_found}")
    print(f"    - Số run khớp bộ lọc: {matched}")

    if df.empty:
        print("[!] Không có dữ liệu run nào khớp với tiêu chí tìm kiếm.")
        return df

    # Export to CSV / JSON
    if out_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False, encoding="utf-8")
        print(f"    - Đã lưu bảng tổng hợp metrics CSV vào: {out_csv}")

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        df.to_json(out_json, orient="records", indent=2, force_ascii=False)
        print(f"    - Đã lưu bảng tổng hợp JSON vào: {out_json}")

    if download_files and out_dir:
        print(f"    - Đã tải toàn bộ artifacts/file chi tiết vào thư mục: {out_dir}")

    # Display short pivot if test_accuracy present
    if "test_accuracy" in df.columns and "dataset_id" in df.columns and "strategy" in df.columns:
        valid_acc = df.dropna(subset=["test_accuracy"])
        if not valid_acc.empty:
            print("\n[+] TÓM TẮT ĐỘ CHÍNH XÁC TEST TRUNG BÌNH (%):")
            pivot = valid_acc.pivot_table(
                index="dataset_id",
                columns="strategy",
                values="test_accuracy",
                aggfunc=["count", lambda x: round(x.mean() * 100, 2)],
            )
            print(pivot)

    print("=" * 65)
    return df


def main():
    parser = argparse.ArgumentParser(description="Fetch and export W&B experimental runs")
    parser.add_argument("--project", type=str, default="dynamic-ddcl", help="W&B project name")
    parser.add_argument("--entity", type=str, default=None, help="W&B entity (user or team name)")
    parser.add_argument("--dataset", type=str, default=None, help="Filter runs by dataset_id")
    parser.add_argument("--tag", type=str, default=None, help="Filter runs by tag")
    parser.add_argument("--download-files", action="store_true", help="Download raw metrics.json/trace.jsonl files")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/runs_from_wandb"), help="Folder to save run files")
    parser.add_argument("--out-csv", type=Path, default=Path("reports/wandb_runs_summary.csv"), help="Path to export CSV")
    parser.add_argument("--out-json", type=Path, default=Path("reports/wandb_runs_summary.json"), help="Path to export JSON")
    args = parser.parse_args()

    fetch_wandb_runs(
        project=args.project,
        entity=args.entity,
        dataset_filter=args.dataset,
        tag_filter=args.tag,
        download_files=args.download_files,
        out_dir=args.out_dir,
        out_csv=args.out_csv,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
