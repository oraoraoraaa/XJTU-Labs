#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

G="gem5/build/RISCV/gem5.opt"
S="framework/cssys_se.py"
OPTS="8 2799"
SLIM_CORE="--width 4 --rob 64 --iq 32 --lq 16 --sq 16 --int-regs 128 --btb-entries 64 --bp bimode"
MED_CORE="--width 6 --rob 96 --iq 32 --lq 16 --sq 16 --int-regs 160 --btb-entries 64 --bp bimode"
WIDE_CORE="--width 8 --rob 128 --iq 48 --lq 24 --sq 24 --int-regs 192 --btb-entries 64 --bp bimode"
L2_128_4W="--l1i-size 4kB --l1d-size 16kB --l2-size 128kB --l2-assoc 4 --l2-repl random"
L2_128_2W="--l1i-size 4kB --l1d-size 8kB --l2-size 128kB --l2-assoc 2 --l2-repl random"

run_pt() {
  local name="$1"
  local bin="$2"
  shift 2
  mkdir -p "out/lab7/${name}"
  echo "[START] ${name} (${bin})"
  "$G" --outdir="out/lab7/${name}" "$S" \
    --cmd "bench/bin/riscv/${bin}" --options "$OPTS" \
    --cpu o3 --auto-latency on "$@" \
    > "out/lab7/${name}/run.log" 2>&1
  echo "[DONE ] ${name}: $(grep checksum out/lab7/${name}/run.log || echo MISSING_CHECKSUM)"
}

# Phase 1-3: 15 systematic search configurations (s01..s15)
run_pt s01 qnn_accel     --accel l2bus  --accel-pe 32 &
run_pt s02 qnn           $WIDE_CORE --l1i-size 4kB --l1d-size 32kB --l2-size 128kB --l2-assoc 4 --l2-repl random &
run_pt s03 qnn_dotp8x4c  --dotp8-units 4 --dotp8-lat 3 --width 6 --rob 128 --iq 48 --lq 32 --sq 24 --int-regs 192 --btb-entries 64 --bp bimode --l1i-size 4kB --l1d-size 32kB --l2-size 128kB --l2-assoc 4 --l2-repl random &
run_pt s04 qnn_accel_b2  --accel l2bus  --accel-pe 32  --accel-outstanding 8 $SLIM_CORE $L2_128_4W &
run_pt s05 qnn_accel_b8  --accel membus --accel-pe 64  --accel-outstanding 8 --no-l2 $MED_CORE --l1i-size 4kB --l1d-size 32kB &
run_pt s06 qnn_accel_b4  --accel l2bus  --accel-pe 96  --accel-outstanding 8 $SLIM_CORE $L2_128_4W &
run_pt s07 qnn_accel_b8  --accel l2bus  --accel-pe 128 --accel-outstanding 8 $SLIM_CORE $L2_128_4W &
run_pt s08 qnn_accel_b2  --accel l2bus  --accel-pe 64  --accel-outstanding 8 $MED_CORE  $L2_128_4W &
wait

run_pt s09 qnn_accel_b4  --accel l2bus  --accel-pe 96  --accel-outstanding 8 $MED_CORE  $L2_128_4W &
run_pt s10 qnn_accel_b2  --accel l2bus  --accel-pe 32  --accel-outstanding 8 $WIDE_CORE $L2_128_4W &
run_pt s11 qnn_accel_b8  --accel membus --accel-pe 128 --accel-outstanding 8 --no-l2 $WIDE_CORE --l1i-size 4kB --l1d-size 32kB &
run_pt s12 qnn_accel_b4  --accel membus --accel-pe 64  --accel-outstanding 8 --no-l2 $SLIM_CORE --l1i-size 4kB --l1d-size 16kB &
run_pt s13 qnn_accel_b4  --accel membus --accel-pe 96  --accel-outstanding 8 --no-l2 $MED_CORE  --l1i-size 4kB --l1d-size 32kB &
run_pt s14 qnn_accel_b8  --accel l2bus  --accel-pe 112 --accel-outstanding 8 $MED_CORE  $L2_128_2W &
run_pt s15 qnn_accel_b8  --accel l2bus  --accel-pe 160 --accel-outstanding 8 $SLIM_CORE $L2_128_2W &
wait

# Phase 4: 3 adaptive refinement points (s16..s18, total 18 <= 20)
run_pt s16 qnn_accel_b4  --accel l2bus  --accel-pe 96  --accel-outstanding 8 --width 6 --rob 128 --iq 32 --lq 16 --sq 16 --int-regs 160 --btb-entries 64 --bp tournament --l1i-size 4kB --l1d-size 16kB --l2-size 128kB --l2-assoc 2 --l2-repl random &
run_pt s17 qnn_accel_b4  --accel l2bus  --accel-pe 72  --accel-outstanding 8 --width 6 --rob 128 --iq 48 --lq 16 --sq 16 --int-regs 160 --btb-entries 64 --bp tournament --l1i-size 4kB --l1d-size 32kB --l2-size 128kB --l2-assoc 2 --l2-repl random &
run_pt s18 qnn_accel_b8  --accel l2bus  --accel-pe 120 --accel-outstanding 8 --width 4 --rob 96 --iq 40 --lq 16 --sq 16 --int-regs 144 --btb-entries 64 --bp tournament --l1i-size 4kB --l1d-size 32kB --l2-size 128kB --l2-assoc 2 --l2-repl random &
wait

# Appendix C: Width cost comparison (X1..X4, excluded from 20-point search budget)
APPC_BASE="--rob 96 --iq 32 --lq 16 --sq 16 --int-regs 160 --btb-entries 64 --bp bimode --l1i-size 4kB --l1d-size 16kB --l2-size 128kB --l2-assoc 4 --l2-repl random"
run_pt appc_X1 qnn           --width 8 $APPC_BASE &
run_pt appc_X2 qnn           --width 4 $APPC_BASE &
run_pt appc_X3 qnn_accel_b2  --accel l2bus --accel-pe 32 --accel-outstanding 8 --width 8 $APPC_BASE &
run_pt appc_X4 qnn_accel_b2  --accel l2bus --accel-pe 32 --accel-outstanding 8 --width 4 $APPC_BASE &
wait

echo "=== Full Lab 7 Summary ==="
python3 framework/area.py out/lab7/base out/lab7/s*

