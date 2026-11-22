#!/usr/bin/env bash
# Chạy toàn bộ E2 song song (4 tập x 2 điều kiện x 10 seed). Chạy từ thư mục ML/:
#   bash ML_Project_DDDCL/tools/ensemble_gap/run_e2_all.sh
# Mỗi tiến trình bỏ qua seed đã có file kết quả, nên chạy lại an toàn.
set -u
PY=.venv-author-tf/Scripts/python.exe
SCRIPT=ML_Project_DDDCL/tools/ensemble_gap/e2_author_ensemble.py
LOG=ML_Project_DDDCL/outputs/ensemble_gap/_logs
mkdir -p "$LOG"
export PYTHONIOENCODING=utf-8
run() { "$PY" "$SCRIPT" --dataset "$1" --condition "$2" --seeds "${@:3}" > "$LOG/$1_$2_$3.log" 2>&1 & }
for cond in author complement; do
  run Haberman "$cond" 0 1 2 3 4 5 6 7 8 9
  run Liver_Disorder "$cond" 0 1 2 3 4 5 6 7 8 9
  run New-Thyroid "$cond" 0 1 2 3 4 5 6 7 8 9
  run Pima_Indians_Diabetes "$cond" 0 1 2 3 4
  run Pima_Indians_Diabetes "$cond" 5 6 7 8 9
done
wait
echo "E2 done"
