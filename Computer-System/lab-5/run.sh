#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
CSSYS_SETUP_FOR_BUILD=1 source ../setup.sh

# Task 5: Functional verification (checksum + histogram + md5)
for v in qnn qnn_dotp8my qnn_dotp8 qnn_dotp8u4 qnn_dotp8x2 qnn_dotp8x4 qnn_dotp8x4c; do
  echo "=== $v ==="
  gem5/build/RISCV/gem5.opt --outdir=out/ck_$v framework/cssys_se.py \
    --cmd bench/bin/riscv/$v --options "8 2799" --cpu atomic 2>/dev/null \
    | grep -E "checksum|histogram"
done | tee results/task5_checksum.txt
md5 -r bench/bin/riscv/qnn bench/bin/riscv/qnn_dotp8my | tee results/task5_md5.txt

# Task 6a: Main performance table (--cpu o3 --dotp8-lat 3 across all 7 variants)
for v in qnn qnn_dotp8my qnn_dotp8 qnn_dotp8u4 qnn_dotp8x2 qnn_dotp8x4 qnn_dotp8x4c; do
  python3 framework/sweep.py --name lab5_$v --bench $v --bench-args "8 2799" \
    --base "--cpu o3 --dotp8-lat 3" --jobs 1
done

COLS="insts cycles ipc l1d_mshr_misses rob_full_events iq_full_events lq_full_events fetch_cache_lines icache_stall_cycles"
python3 - <<'EOF' | tee results/lab5_main_report.txt
import csv
variants = ["qnn", "qnn_dotp8my", "qnn_dotp8", "qnn_dotp8u4", "qnn_dotp8x2", "qnn_dotp8x4", "qnn_dotp8x4c"]
cols = ["insts", "cycles", "ipc", "l1d_mshr_misses", "rob_full_events", "iq_full_events", "lq_full_events", "fetch_cache_lines", "icache_stall_cycles"]
print(f"{'version':14s}" + "".join(f"{c:>18s}" for c in cols))
for v in variants:
    with open(f"results/lab5_{v}.csv") as f:
        r = list(csv.DictReader(f))[0]
    print(f"{v:14s}" + "".join(f"{float(r[c]):18.3f}" if c == "ipc" else f"{int(float(r[c])):18d}" for c in cols))
EOF

# Task 6b: Latency sweep (dotp8-lat=1,2,3,4,6,8)
for v in qnn_dotp8 qnn_dotp8x2 qnn_dotp8x4c; do
  python3 framework/sweep.py --name lab5_lat_$v --bench $v --bench-args "8 2799" \
    --base "--cpu o3" --vary dotp8-lat=1,2,3,4,6,8 --jobs 6
  echo "--- $v ---"
  python3 framework/report.py results/lab5_lat_$v.csv cycles ipc insts fetch_cache_lines icache_stall_cycles
done | tee results/lab5_lat_report.txt
