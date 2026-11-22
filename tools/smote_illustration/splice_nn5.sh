#!/usr/bin/env bash
# Regenerate the TikZ frames NN5a--NN5c and replace them in Dynamic_DDCL_Reproduction/sections/05_analysis.tex.
# Run from ML_Project_DDDCL:  bash tools/smote_illustration/splice_nn5.sh
set -eu
.venv/Scripts/python.exe tools/smote_illustration/s4_make_tikz.py
F=../Dynamic_DDCL_Reproduction/sections/05_analysis.tex
s=$(grep -nF "% NN5a--NN5c: SMOTE trong code tac gia" "$F" | cut -d: -f1)
d=$(grep -nF '\begin{frame}{NN5d' "$F" | cut -d: -f1)
[ -n "$s" ] && [ -n "$d" ]
head -n $((s-2)) "$F" > /tmp/an_splice.tex
cat outputs/smote_illustration/nn5_frames.tex >> /tmp/an_splice.tex
tail -n +$((d-1)) "$F" >> /tmp/an_splice.tex
cp /tmp/an_splice.tex "$F"
grep -n 'begin{frame}{NN5' "$F"
