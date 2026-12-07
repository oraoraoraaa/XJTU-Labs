#!/usr/bin/env bash
# Offline acceptance check runner for XJTU OS Lab (Tasks 2 & 3).
# Usage:
#   ./run.sh            # Run all offline acceptance checks end-to-end (no LLM API calls)
#   Or copy-paste any individual `python ...` line below after `source .venv/bin/activate`.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

echo "================================================================"
echo " [0] Prepare Lab Fixtures"
echo "================================================================"
python prepare_lab.py

echo ""
echo "================================================================"
echo " [1] Course Built-In Validation & Unit Tests"
echo "================================================================"
if grep -qi "openeuler" /etc/os-release 2>/dev/null; then
  python validate_lab.py --stage all --require-openeuler --require-version 24.03
else
  # On non-openEuler dev machines (e.g. Arch Linux), run portable validation:
  python validate_lab.py --stage all
fi

python -m unittest test_framework test_setup -v
python -m unittest test_student_acceptance -v
python -m unittest test_student_custom -v

echo ""
echo "================================================================"
echo " [2] Parameter Comparisons & Controlled Workload Experiments"
echo "================================================================"
python experiments.py --module all --controlled

echo ""
echo "================================================================"
echo " [3] TA Task 2 Offline Auto-Check (No LLM Calls)"
echo "================================================================"
python acceptance_scripts/ta_task2_check.py --set A --skip-provided

echo ""
echo "================================================================"
echo " [4] TA Task 3 Offline Auto-Check (Config, Secrets, Reports, 8 Fault Injections)"
echo "================================================================"
python acceptance_scripts/ta_task3_check.py
python acceptance_scripts/ta_task3_check.py --questions

echo ""
echo "All offline acceptance checks finished."

# ==============================================================================
# Copy-Paste Reference Commands (NOT executed automatically by ./run.sh)
# ==============================================================================
#
# --- Task 2: Switch question bank (A / B / C / D) or single module ---
# python acceptance_scripts/ta_task2_check.py --set A
# python acceptance_scripts/ta_task2_check.py --set B
# python acceptance_scripts/ta_task2_check.py --set C
# python acceptance_scripts/ta_task2_check.py --set D
# python acceptance_scripts/ta_task2_check.py --module memory
# python acceptance_scripts/ta_task2_check.py --module filesystem
# python acceptance_scripts/ta_task2_check.py --module process
#
# --- Task 2: On-site parameter change (predict first, then run!) ---
# python acceptance_scripts/ta_task2_check.py --c3 memory
# python acceptance_scripts/ta_task2_check.py --c3 filesystem
# python acceptance_scripts/ta_task2_check.py --c3 process
#
# --- Task 2: Ad-hoc TA custom inputs ---
# python acceptance_scripts/ta_task2_check.py --pages 3,0,3,1,0,2,3 --frames 2
# python acceptance_scripts/ta_task2_check.py --jobs A:0:4,B:1:5,C:2:1 --quantum 3
# python acceptance_scripts/ta_task2_check.py --blocks 32
#
# --- Task 2: Single MCP tool checks ---
# python mcp_check.py --list
# python mcp_check.py get_time --unwrap
# python mcp_check.py get_memory_info --unwrap
# python mcp_check.py list_top_processes --args '{"limit":5}' --unwrap
# python mcp_check.py get_process_memory --args "{\"pid\":$$,\"max_maps\":5}" --unwrap
# python mcp_check.py sample_process_memory --args "{\"pid\":$$,\"samples\":3,\"interval\":0.1}" --unwrap
# python mcp_check.py get_filesystem_info --unwrap
# python mcp_check.py analyze_file_distribution --unwrap
# python mcp_check.py trace_file_access --args '{"seconds":1.0}' --unwrap
# python mcp_check.py get_process_tree --unwrap
# python mcp_check.py monitor_context_switches --args '{"seconds":0.2}' --unwrap
# python mcp_check.py analyze_scheduling --args '{"seconds":0.2}' --unwrap
# python mcp_check.py get_process_schedstat --args "{\"pid\":$$,\"seconds\":0.2}" --unwrap
#
# --- Task 3: Live LLM diagnostic queries via host_deepseek.py (spends API quota) ---
# 1. Run the TA's chosen question via your host_deepseek.py (connects to oslab over SSH):
# python host_deepseek.py "<L-2 题目原文>" --output evidence/live/task3-live-L-2.json

# 2. Let ta_task3_check.py verify your generated report (needs NO config.local.json or MAAS_API_KEY!):
# python acceptance_scripts/ta_task3_check.py --live evidence/live/task3-live-L-2.json --question L-2
