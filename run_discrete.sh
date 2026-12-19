#!/usr/bin/env bash
set -euo pipefail

# Save as bayesian_bss/run_discrete.sh (repo root).
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# Every relative path (CLI and pickled configs) is resolved from the repo root.
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Edit the arguments below.
# EXPERIMENT_NAME is the entry-point name:
#   broad  -> ${OUTPUT_DIR}/${EXPERIMENT_NAME}_initial_condition
#   narrow -> ${OUTPUT_DIR}/${EXPERIMENT_NAME}_complete_experiment
# MODE=pipeline runs broad -> mode selection -> narrow and resumes automatically
# (FIRST_RUN is ignored in pipeline mode). MODE=broad / MODE=narrow run one step;
# to resume them, set FIRST_RUN=--no-first-run.
EXPERIMENT_NAME="discrete_final"
N_REALIZATIONS=200
MODE="pipeline"
OUTPUT_DIR="./discrete_experiment/output"
SEED=100
FIRST_RUN="--first-run"
export JAX_ENABLE_X64=True
export JAX_PLATFORMS=cpu
export PYTHONHASHSEED=0
mkdir -p "${OUTPUT_DIR}"
"$PYTHON_BIN" -m pip freeze > "${OUTPUT_DIR}/${EXPERIMENT_NAME}_requirements.lock.txt"
exec "$PYTHON_BIN" -u -m src.run_discrete \
    --experiment-name "$EXPERIMENT_NAME" \
    --mode "$MODE" \
    --n-realizations "$N_REALIZATIONS" \
    --output-dir "$OUTPUT_DIR" \
    --seed "$SEED" \
    $FIRST_RUN \
    --create-folder-structure
