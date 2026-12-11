#!/usr/bin/env bash
# Reproduction of the six reproduced models: hyper-parameter selection on the dev split and the table runs.  Every
# step is resumable: finished runs (existing result JSONs) are skipped, so the script can be re-run after an
# interruption.  Finished runs whose stored config differs from the plan's (e.g. after a new hyper-parameter
# selection) stop the launcher; REPLACE_STALE=1 (exactly) moves them aside (results/stale/, runs/_stale/) and
# re-runs them.
#   GPUS="0 1 2 3 4 5" WORKERS=8 bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
GPUS=${GPUS:-"0 1 2 3 4 5"}
WORKERS=${WORKERS:-8}
mkdir -p logs
RS=(); [ "${REPLACE_STALE:-0}" = 1 ] && RS=(--replace-stale)
launch() { $PY experiments/launch.py --plan "$@" --gpus $GPUS --workers-per-gpu "$WORKERS" "${RS[@]}"; }

# 0. data (PINN4SOH's XJTU csv files at a pinned commit, sha256-checked) and tests
bash scripts/get_data.sh
$PY -m pytest -q tests/

# 1. hyper-parameter selection on the battery-level dev split (test batteries never used)
launch hp_ours hp_baselines 2>&1 | tee logs/hp.log
$PY experiments/select_hp.py                      # -> results/hp_selection.md, results/selected_configs.json
#    select_hp stops the pipeline with status 3 if an optimum lies on an extendable grid edge (any knob): add the
#    suggested value to plans.EXTRA[model][knob] and re-run from step 1 (status 1 = planned runs missing: re-run 1)
launch hp_lf 2>&1 | tee logs/hp_lf.log            # leakage-free scaling: learning rate re-selected
$PY experiments/select_hp.py --exp hp_lf          # -> results/selected_configs_lf.json (LR edges: plans.EXTRA_LF_LRS)

# 2. table runs (10 seeds each): all-dataset fixed split, single-protocol settings and protocol pairs (per-battery
#    scaling), fixed split and single-protocol settings (leakage-free scaling)
launch table1 table2 table3 table1_lf table3_lf 2>&1 | tee logs/tables.log

# 3. the cycle-index-only references and the per-run CSVs
$PY experiments/reference_t_only.py               # -> results/reference_t_only.json
$PY experiments/export_runs.py                    # -> results/runs/<exp>.csv
