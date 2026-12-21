#!/usr/bin/env bash
# Set up ScienceWorld for MetaEnv. Idempotent; no sudo. Needs: conda.
#
#   1. conda env metaenv-scienceworld: Python 3.10.22, OpenJDK 11 (conda-forge), and the pinned Python packages of
#      envs/scienceworld/requirements.lock.txt, among them scienceworld==1.2.3 from PyPI
#   2. a check that the simulator starts and that the pinned package has the task variations our splits name
#
# ScienceWorld needs no data download: the PyPI package contains the simulator (a jar) and all tasks. The script
# only records the installed version in $METAENV_DATA/scienceworld/VERSION (METAENV_DATA defaults to <repository>/data).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${METAENV_DATA:-$REPO/data}/scienceworld"
ENVDIR="$REPO/envs/scienceworld"
ENV_NAME=metaenv-scienceworld

command -v conda >/dev/null || { echo "error: conda is not on PATH" >&2; exit 1; }
export PYTHONNOUSERSITE=1

echo "== 1/2 conda env $ENV_NAME"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "exists; checking the pinned packages"
    conda run --no-capture-output -n "$ENV_NAME" python -m pip install -q -r "$ENVDIR/requirements.lock.txt"
else
    # The libmamba solver, where conda has it, resolves the environment in seconds instead of many minutes.
    SOLVER=()
    conda env create --help 2>/dev/null | grep -q -- '--solver' && conda list -n base 2>/dev/null | grep -q '^conda-libmamba-solver' && SOLVER=(--solver libmamba)
    conda env create -q "${SOLVER[@]}" -f "$ENVDIR/environment.yml"
fi

echo "== 2/2 simulator check"
mkdir -p "$DATA"
# The simulator is started from $DATA so that nothing is written into the repository.
(cd "$DATA" && PYTHONPATH="$REPO" conda run --no-capture-output -n "$ENV_NAME" \
    python "$REPO/metaenv/benchmarks/scienceworld/splits.py" --check "$REPO/splits/scienceworld" --version-file "$DATA/VERSION")

echo "ScienceWorld is set up: env $ENV_NAME ($(cat "$DATA/VERSION"))"
