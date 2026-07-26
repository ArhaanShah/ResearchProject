#!/usr/bin/env bash
# Reproduce the Trajectory pitch result end-to-end on real Qwen2.5-0.5B.
#
#   bash multilora_rl_system/reproduce.sh           # full: 5 seeds × 4 schedulers
#   bash multilora_rl_system/reproduce.sh --fast    # smoke: 1 seed, 2 schedulers
#
# Produces:
#   multilora_rl_system/pitch_results.json
#   multilora_rl_system/pitch_figs/{fig1_experiment_time,fig2_gantt,fig3_reward_parity}.png
#   multilora_rl_system/pitch_figs/summary.md
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
[ -x "$PY" ] || PY=python

echo "==> Running multi-seed staggered benchmark (real Qwen training)"
"$PY" multilora_rl_system/run_pitch_benchmark.py "${@:-}"

echo "==> Aggregating + plotting"
"$PY" multilora_rl_system/analyze_pitch.py

echo "==> Done. See multilora_rl_system/pitch_figs/summary.md"
