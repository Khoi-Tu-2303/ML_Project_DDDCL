#!/usr/bin/env bash
# Chạy E7 song song (4 tập x 2 điều kiện x 10 seed). Chạy từ ML_Project_DDDCL:
#   bash tools/experiment/run_group_pipeline_on_author_files_all.sh
# Mỗi tiến trình bỏ qua seed đã có kết quả nên chạy lại an toàn.
set -u
PY=.venv/Scripts/python.exe
S=tools/experiment/group_pipeline_on_author_files.py
L=outputs/ensemble_gap/_logs
mkdir -p "$L"
export PYTHONIOENCODING=utf-8
run() { "$PY" "$S" --dataset "$1" --condition "$2" --seeds "${@:3}" > "$L/e7_$1_$2_$3.log" 2>&1 & }
for c in A B; do
  run haberman "$c" 0 1 2 3 4 5 6 7 8 9
  run liver "$c" 0 1 2 3 4 5 6 7 8 9
  run new_thyroid "$c" 0 1 2 3 4 5 6 7 8 9
  run pima "$c" 0 1 2 3 4
  run pima "$c" 5 6 7 8 9
done
wait
echo "E7 done"
