#!/usr/bin/env bash
# Set up SimuHome for MetaEnv. Idempotent; no sudo, no docker, no display, no GPU. Needs: git, conda.
#
#   1. conda env metaenv-simuhome (Python 3.13, envs/simuhome/requirements.lock.txt)
#   2. upstream source and its 600 episodes at the pinned commit -> $METAENV_DATA/simuhome/SimuHome (unmodified)
#
# Environment: METAENV_DATA (default <repository>/data).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${METAENV_DATA:-$REPO/data}/simuhome"
ENVDIR="$REPO/envs/simuhome"
ENV_NAME=metaenv-simuhome
UPSTREAM=https://github.com/holi-lab/SimuHome.git
COMMIT=83d28837b69f0cbf1bc02ed5334cb8b561a9d54d

for tool in git conda; do
    command -v "$tool" >/dev/null || { echo "error: $tool is not on PATH" >&2; exit 1; }
done

echo "== 1/2 conda env $ENV_NAME"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "exists; checking the pinned packages"
    PYTHONNOUSERSITE=1 conda run --no-capture-output -n "$ENV_NAME" python -m pip install -q -r "$ENVDIR/requirements.lock.txt"
else
    PYTHONNOUSERSITE=1 conda env create -q -y -f "$ENVDIR/environment.yml"
fi

echo "== 2/2 upstream source at ${COMMIT:0:7} -> $DATA/SimuHome"
mkdir -p "$DATA"
[ -d "$DATA/SimuHome/.git" ] || git clone -q "$UPSTREAM" "$DATA/SimuHome"
if [ "$(git -C "$DATA/SimuHome" rev-parse HEAD)" != "$COMMIT" ]; then
    git -C "$DATA/SimuHome" fetch -q origin "$COMMIT" 2>/dev/null || git -C "$DATA/SimuHome" fetch -q origin
    git -C "$DATA/SimuHome" checkout -q "$COMMIT"
fi
n=$(find "$DATA/SimuHome/data/benchmark" -maxdepth 1 -name '*.json' | wc -l)
[ "$n" -eq 600 ] || { echo "error: expected 600 episode files, found $n" >&2; exit 1; }
[ -f "$DATA/SimuHome/data/vector_db/matter_index/index.faiss" ] || { echo "error: the documentation index is missing" >&2; exit 1; }

# The agent, the tools and the simulator import; the split files are the ones this commit gives.
(cd "$DATA/SimuHome" && PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 conda run --no-capture-output -n "$ENV_NAME" python -c "
import src.simulator.api.app, src.agents.tools, src.pipelines.episode_evaluation.runner, prompts.agents.react
print('imports ok:', len(src.agents.tools.TOOL_REGISTRY), 'tools')")
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
(cd "$REPO" && PYTHONNOUSERSITE=1 conda run --no-capture-output -n "$ENV_NAME" python -m metaenv.benchmarks.simuhome.make_split "$DATA/SimuHome" "$TMP" >/dev/null)
for f in homes dev test dev180 dev120 dev_trial; do
    cmp -s "$TMP/$f.json" "$REPO/splits/simuhome/$f.json" || { echo "error: splits/simuhome/$f.json is not reproduced from this clone" >&2; exit 1; }
done
echo "splits reproduced"

echo "SimuHome is set up: env $ENV_NAME, source $DATA/SimuHome"
