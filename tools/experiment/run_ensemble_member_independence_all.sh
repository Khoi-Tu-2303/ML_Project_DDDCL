#!/usr/bin/env bash
# Chạy E8 (4 tập x 2 điều kiện x 3 ô x 10 seed), tối đa 14 tiến trình song song. Chạy từ ML_Project_DDDCL:
#   bash tools/experiment/run_ensemble_member_independence_all.sh
# Mỗi tiến trình bỏ qua seed đã có kết quả nên chạy lại an toàn.
set -u
PY=.venv/Scripts/python.exe
S=tools/experiment/ensemble_member_independence.py
L=outputs/ensemble_gap/_logs
mkdir -p "$L"
export PYTHONIOENCODING=utf-8
MAXJ=14
for ds in pima liver haberman new_thyroid; do
  for c in A B; do
    for cell in I V IV; do
      while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do sleep 5; done
      "$PY" "$S" --dataset "$ds" --condition "$c" --cell "$cell" --seeds 0 1 2 3 4 5 6 7 8 9 \
        > "$L/e8_${ds}_${c}_${cell}.log" 2>&1 &
    done
  done
done
wait
echo "E8 done"
