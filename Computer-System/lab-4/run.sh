#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
CSSYS_SETUP_FOR_BUILD=1 source ../setup.sh

# Task 1: Dispatch/pipeline width sweep on qnn
python3 framework/sweep.py --name lab4_width --bench qnn --bench-args "8 2799" \
  --base "--cpu o3" --vary width=1,2,4,8 --jobs 4
python3 framework/report.py results/lab4_width.csv cycles ipc \
  rob_full_events iq_full_events lq_full_events sq_full_events \
  l1d_mlp load_to_use squash_ratio > results/lab4_width_report.txt

# Task 2a: ROB capacity sweep
python3 framework/sweep.py --name lab4_rob --bench qnn --bench-args "8 2799" \
  --base "--cpu o3" --vary rob=32,64,128,192,384 --jobs 5
python3 framework/report.py results/lab4_rob.csv cycles ipc \
  rob_full_events iq_full_events lq_full_events l1d_mlp load_to_use > results/lab4_rob_report.txt

# Task 2b: LQ capacity sweep
python3 framework/sweep.py --name lab4_lq --bench qnn --bench-args "8 2799" \
  --base "--cpu o3" --vary lq=8,16,32,64,128 --jobs 5
python3 framework/report.py results/lab4_lq.csv cycles ipc \
  lq_full_events sq_full_events iq_full_events rob_full_events \
  l1d_mlp load_to_use l1d_misses > results/lab4_lq_report.txt

# Task 2c: IQ capacity sweep (with --lq 64 and mandatory control without --lq 64)
python3 framework/sweep.py --name lab4_iq --bench qnn --bench-args "8 2799" \
  --base "--cpu o3 --lq 64" --vary iq=16,32,64,128 --jobs 4
python3 framework/report.py results/lab4_iq.csv cycles ipc \
  iq_full_events rob_full_events lq_full_events l1d_mlp load_to_use > results/lab4_iq_report.txt

python3 framework/sweep.py --name lab4_iq_nolq --bench qnn --bench-args "8 2799" \
  --base "--cpu o3" --vary iq=16,32,64,128 --jobs 4
python3 framework/report.py results/lab4_iq_nolq.csv cycles ipc \
  iq_full_events rob_full_events lq_full_events l1d_mlp load_to_use > results/lab4_iq_nolq_report.txt

# Task 3a: Branch predictors on qnn
python3 framework/sweep.py --name lab4_bp_qnn --bench qnn --bench-args "8 2799" \
  --base "--cpu o3" --vary bp=local,bimode,tournament,tage,ltage,tage_sc_l --jobs 6
python3 framework/report.py results/lab4_bp_qnn.csv cycles ipc \
  bp_committed bp_mispredicts bp_miss_rate bp_mpki squash_ratio > results/lab4_bp_qnn_report.txt

# Task 3b: Branch predictors on branchy modes 0, 1, 2
for m in 0 1 2; do
  python3 framework/sweep.py --name lab4_branchy$m --bench branchy \
    --bench-args "$m 4096 50 2799" --base "--cpu o3" \
    --vary bp=local,bimode,tournament,tage,tage_sc_l --jobs 5
  python3 framework/report.py results/lab4_branchy$m.csv insts cycles ipc \
    bp_committed bp_mispredicts bp_miss_rate squashed_insts l1d_mpki > results/lab4_branchy${m}_report.txt
done

# Task 4d: Counter update lag verification (mode 2 experiment + mandatory mode 0 control)
python3 framework/sweep.py --name lab4_lag --bench branchy --bench-args "2 4096 50 2799" \
  --base "--cpu o3 --bp local" --vary width=1,2,3,4,6,8 --jobs 6
python3 framework/report.py results/lab4_lag.csv cycles ipc \
  bp_committed bp_mispredicts bp_miss_rate squashed_insts squash_ratio > results/lab4_lag_report.txt

python3 framework/sweep.py --name lab4_lag0 --bench branchy --bench-args "0 4096 50 2799" \
  --base "--cpu o3 --bp local" --vary width=1,2,3,4,6,8 --jobs 6
python3 framework/report.py results/lab4_lag0.csv cycles ipc \
  bp_mispredicts bp_miss_rate squashed_insts squash_ratio > results/lab4_lag0_report.txt

# Task 5: Width x branch predictor interaction on branchy mode 0
python3 framework/sweep.py --name lab4_wxbp --bench branchy --bench-args "0 4096 50 2799" \
  --base "--cpu o3" --vary width=1,2,4,8 --vary bp=local,tage --jobs 8
python3 framework/report.py results/lab4_wxbp.csv cycles ipc \
  bp_mispredicts bp_miss_rate squashed_insts squash_ratio > results/lab4_wxbp_report.txt

# Task 6: BTB capacity sweep on qnn
python3 framework/sweep.py --name lab4_btb --bench qnn --bench-args "8 2799" \
  --base "--cpu o3 --bp tournament" --vary btb-entries=8,32,128,512,4096 --jobs 5
python3 framework/report.py results/lab4_btb.csv cycles ipc \
  bp_mispredicts bp_miss_predictor bp_miss_btb btb_hit_rate > results/lab4_btb_report.txt

# Task 7: Combined all-in core scaling on qnn
python3 framework/sweep.py --name lab4_allin --bench qnn --bench-args "8 2799" \
  --base "--cpu o3 --width 8 --rob 384 --iq 128 --lq 128 --sq 64 --int-regs 512 --bp tage_sc_l" \
  --vary l1d-size=32kB --jobs 1
python3 framework/report.py results/lab4_allin.csv cycles ipc \
  rob_full_events iq_full_events lq_full_events sq_full_events \
  bp_miss_rate l1d_mlp load_to_use squash_ratio > results/lab4_allin_report.txt

# Thinking Question 1: Verify Lab 3 Q6 under timing CPU
python3 framework/sweep.py --name lab4_l3timing --bench qnn --bench-args "8 2799" \
  --base "--cpu timing --l1d-size 64kB --l1d-assoc 4" \
  --vary l1d-repl=lru,mru,random,lfu,bip --jobs 5
python3 framework/report.py results/lab4_l3timing.csv cycles ipc \
  l1d_misses l1d_mshr_misses l1d_mlp > results/lab4_l3timing_report.txt
