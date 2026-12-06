#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/src"

python build_panels.py
python build_panels.py --horizon 96 --stride 16
for s in 24 12 8 2; do
  python build_panels.py --stride "$s" --names ETTh1 ETTh2 ETTm1 Weather river
done
python build_panels.py --stride 1 --names ETTh1 ETTh2
python build_reference.py --model bolt
python build_reference.py --model moirai

python proposals.py
python proposals.py --panel _bolt
python proposals.py --panel _moirai
python proposals.py --panel _h96 --stride 16
for s in 24 12 8 2 1; do
  python proposals.py --stride "$s"
done
python finetune.py
python merge_finetune.py
python elf.py

python certify_eval.py
python certify_eval.py --scale self
python certify_eval.py --panel _bolt
python certify_eval.py --panel _moirai
python certify_eval.py --panel _h96 --stride 16
for s in 24 12 8 2 1; do
  python certify_eval.py --lite --stride "$s"
done
python certify_eval.py --lite --stride 4 --names ETTh1 ETTh2 ETTm1 Weather river
python score_variants.py
python violation_profile.py
python reserve_gap.py
python timing.py

python analyze_eval.py --stride-study
python analyze_eval.py
python robustness.py
python sweep_summary.py
python motivation.py
python bootstrap.py
python supp_tables.py
python figures.py
