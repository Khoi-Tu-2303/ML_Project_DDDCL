#!/usr/bin/env bash
# Table 3 bằng nguyên văn code tác giả, chạy song song (4 tập x 2 điều kiện x 10 seed). Chạy từ ML_Project_DDDCL:
#   bash tools/experiment/run_author_code_ensemble_all.sh
# Cần repo tác giả ở ../DDCL và môi trường .venv-author-tf trong ML_Project_DDDCL.
# Mỗi tiến trình bỏ qua seed đã có file kết quả, nên chạy lại an toàn.
set -u
PY=.venv-author-tf/Scripts/python.exe
SCRIPT=tools/experiment/author_code_ensemble.py
LOG=outputs/ensemble_gap/_logs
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
echo "author code ensemble done"
