#!/usr/bin/env bash
# τ²-bench: environment `metaenv-tau2bench` (Python 3.12) and the upstream repository at the pinned commit.
#   bash scripts/setup/tau2bench.sh
# Idempotent. Needs conda, git and network access; about 5 minutes and 1.7 GB (checkout 1.1 GB, environment 0.6 GB).
# The checkout goes to ${METAENV_DATA:-<repository>/data}/tau2bench/tau2-bench. Upstream is used unmodified (no patch).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV=metaenv-tau2bench
URL=https://github.com/sierra-research/tau2-bench
COMMIT=768f3d8fe8528b4f32a5096f9ed008ae50f48ead
DATA="${METAENV_DATA:-$REPO/data}/tau2bench"
SRC="$DATA/tau2-bench"

# 1. upstream source and task data at the pinned commit (one commit, no history)
mkdir -p "$DATA"
if [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null || true)" != "$COMMIT" ]; then
  [ -d "$SRC/.git" ] || git init -q "$SRC"
  git -C "$SRC" remote get-url origin >/dev/null 2>&1 || git -C "$SRC" remote add origin "$URL"
  git -C "$SRC" fetch -q --depth 1 origin "$COMMIT"
  git -C "$SRC" checkout -q --detach FETCH_HEAD
fi
echo "upstream: $SRC @ $(git -C "$SRC" rev-parse --short HEAD)"

# 2. environment with the pinned packages, then the upstream package itself (editable: it finds its data/ next to src/)
if ! conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  conda env create -q -f "$REPO/envs/tau2bench/environment.yml"
fi
export PYTHONNOUSERSITE=1
conda run -n "$ENV" pip install -q -r "$REPO/envs/tau2bench/requirements.lock.txt"
conda run -n "$ENV" pip install -q --no-deps -e "$SRC"

# 3. checks: the package imports, and upstream's train / test split is the one recorded in splits/tau2bench/
PYTHONPATH="$REPO" conda run -n "$ENV" python "$REPO/metaenv/benchmarks/tau2bench/export_splits.py" --src "$SRC" \
  --splits "$REPO/splits/tau2bench" --check
PYTHONPATH="$REPO" conda run -n "$ENV" python -c "import tau2, litellm, openai, metaenv.llm; print('$ENV ready: openai', openai.__version__)"
