#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
CSSYS_SETUP_FOR_BUILD=1 source ../setup.sh

# Task 3: Mount point (l2bus / membus) x PE count (8, 16, 32, 64)
python3 framework/sweep.py --name lab6_where_pe \
  --bench qnn_accel --bench-args "8 2799" --base "--cpu o3" \
  --vary accel=l2bus,membus --vary accel-pe=8,16,32,64 --jobs 8
grep -h checksum out/sweeps/lab6_where_pe/*/run.log | sort -u > results/lab6_where_pe_checksums.txt
python3 framework/report.py results/lab6_where_pe.csv \
  insts cycles ipc accel_job_cycles accel_macs_per_cycle \
  accel_bytes_per_cycle accel_stall_frac accel_job_frac > results/lab6_where_pe_report.txt

# Task 4: Outstanding requests (1, 2, 4, 8, 16, 32) at pe=64
python3 framework/sweep.py --name lab6_out \
  --bench qnn_accel --bench-args "8 2799" --base "--cpu o3 --accel-pe 64" \
  --vary accel=l2bus,membus --vary accel-outstanding=1,2,4,8,16,32 --jobs 12
grep -h checksum out/sweeps/lab6_out/*/run.log | sort -u > results/lab6_out_checksums.txt
python3 framework/report.py results/lab6_out.csv \
  cycles accel_job_cycles accel_bytes_per_cycle accel_macs_per_cycle accel_stall_frac > results/lab6_out_report.txt

# Task 5: Batch size (1, 2, 4, 8) x Mount point at pe=32
python3 framework/sweep.py --name lab6_batch \
  --bench qnn_accel --bench-args "8 2799" --base "--cpu o3 --accel-pe 32" \
  --vary bench=qnn_accel,qnn_accel_b2,qnn_accel_b4,qnn_accel_b8 \
  --vary accel=l2bus,membus --jobs 8
grep -Hn checksum out/sweeps/lab6_batch/*/run.log > results/lab6_batch_checksums.txt
python3 framework/report.py results/lab6_batch.csv \
  insts cycles accel_bytes accel_macs_per_byte accel_bytes_per_cycle \
  accel_macs_per_cycle accel_stall_frac accel_job_cycles l1d_misses l2_misses > results/lab6_batch_report.txt

# Task 6b: L2 cache capacity sweep (32kB..512kB) x Mount point at pe=32
python3 framework/sweep.py --name lab6_l2 \
  --bench qnn_accel --bench-args "8 2799" --base "--cpu o3 --accel-pe 32" \
  --vary accel=l2bus,membus --vary l2-size=32kB,64kB,128kB,256kB,512kB --jobs 10
grep -h checksum out/sweeps/lab6_l2/*/run.log | sort -u > results/lab6_l2_checksums.txt
python3 framework/report.py results/lab6_l2.csv \
  cycles accel_job_cycles accel_bytes_per_cycle accel_stall_frac l2_misses dram_bytes > results/lab6_l2_report.txt

# Task 6c: Extract ROI block 2 coherence/snoop/DRAM stats from membus pe=32
awk '/Begin Simulation Statistics/{n++} n==2' \
  out/sweeps/lab6_where_pe/p006_accel-membus_accel-pe-32/stats.txt \
  | grep -E 'accel\.(lineReads|bytesRead)|membus\.snoops|membus\.snoopTraffic|mem_ctrl\.readReqs|dram\.bytesRead::total' \
  > results/task6c_snoop.txt
