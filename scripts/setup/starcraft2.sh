#!/usr/bin/env bash
# Set up the StarCraft II benchmark (TextStarCraft II).
#
#   bash scripts/setup/starcraft2.sh --accept-eula        (or: SC2_ACCEPT_EULA=1 bash scripts/setup/starcraft2.sh)
#
# 1. conda environment `metaenv-starcraft2` (Python 3.10) with the pinned packages of envs/starcraft2/
# 2. TextStarCraft II source at the pinned commit        -> $METAENV_DATA/starcraft2/source
# 3. Blizzard's StarCraft II Linux package, version 4.10 -> $METAENV_DATA/starcraft2/StarCraftII   (4 GB download, 4.7 GB unpacked)
#
# Step 3 unpacks Blizzard's archive with the password "iagreetotheeula". Using that password means that YOU
# accept the Blizzard AI and Machine Learning License:
#     https://blzdistsc2-a.akamaihd.net/AI_AND_MACHINE_LEARNING_LICENSE.html
# The script therefore refuses to unpack unless you pass --accept-eula or set SC2_ACCEPT_EULA=1.
#
# Idempotent: finished steps are skipped. Needs conda, git, curl, unzip. No sudo.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${METAENV_DATA:-$REPO/data}/starcraft2"
ENV_NAME="metaenv-starcraft2"
UPSTREAM_URL="https://github.com/sc2musa/Large-Language-Models-play-StarCraftII"
UPSTREAM_COMMIT="48564d6647c9f39a44d11588f2b9cbefee940fdd"
SC2_URL="${SC2_URL:-https://blzdistsc2-a.akamaihd.net/Linux/SC2.4.10.zip}"
SC2_SHA256="1052f249f30a242bf5e17cc3315324919f9689307ca6dbcdb30bb41ea3004884"
MAPS="Ladder2019Season1/AutomatonLE Ladder2019Season1/KairosJunctionLE Ladder2019Season1/CyberForestLE Ladder2019Season1/KingsCoveLE"

ACCEPT="${SC2_ACCEPT_EULA:-0}"
for a in "$@"; do
  case "$a" in
    --accept-eula) ACCEPT=1 ;;
    -h|--help) sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $a" >&2; exit 2 ;;
  esac
done
for tool in conda git curl unzip; do
  command -v "$tool" >/dev/null || { echo "missing required tool: $tool" >&2; exit 1; }
done
mkdir -p "$DATA"

echo "== [1/3] conda environment $ENV_NAME"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda env create -f "$REPO/envs/starcraft2/environment.yml"
fi
PYTHONNOUSERSITE=1 conda run --no-capture-output -n "$ENV_NAME" python -m pip install --no-user -q -r "$REPO/envs/starcraft2/requirements.lock.txt"

echo "== [2/3] TextStarCraft II source @ ${UPSTREAM_COMMIT:0:7}"
SRC="$DATA/source"
if [ ! -d "$SRC/.git" ]; then
  git clone "$UPSTREAM_URL" "$SRC"
fi
if [ "$(git -C "$SRC" rev-parse HEAD)" != "$UPSTREAM_COMMIT" ]; then
  git -C "$SRC" fetch -q origin "$UPSTREAM_COMMIT" 2>/dev/null || git -C "$SRC" fetch -q origin
  git -C "$SRC" checkout -q --detach "$UPSTREAM_COMMIT"
fi

echo "== [3/3] StarCraft II 4.10 (Linux package)"
SC2="$DATA/StarCraftII"
if [ ! -d "$SC2/Versions/Base75689" ]; then
  if [ "$ACCEPT" != "1" ]; then
    cat >&2 <<EOF
The StarCraft II Linux package is distributed by Blizzard under the AI and Machine Learning License:
    https://blzdistsc2-a.akamaihd.net/AI_AND_MACHINE_LEARNING_LICENSE.html
Read it. If you accept it, run this script again with --accept-eula (or SC2_ACCEPT_EULA=1).
Nothing of the game was downloaded or unpacked.
EOF
    exit 2
  fi
  ZIP="$DATA/SC2.4.10.zip"
  if ! { [ -f "$ZIP" ] && echo "$SC2_SHA256  $ZIP" | sha256sum -c --status; }; then
    curl -fL -C - --retry 5 --retry-delay 10 -o "$ZIP" "$SC2_URL"
    echo "$SC2_SHA256  $ZIP" | sha256sum -c --status || { echo "checksum mismatch: $ZIP (delete it and rerun)" >&2; exit 1; }
  fi
  rm -rf "$DATA/.unpack" && mkdir -p "$DATA/.unpack"
  # The password is Blizzard's way of recording that the license was accepted (see above).
  unzip -q -P iagreetotheeula "$ZIP" -d "$DATA/.unpack"
  rm -rf "$SC2" && mv "$DATA/.unpack/StarCraftII" "$SC2" && rmdir "$DATA/.unpack"
  [ "${SC2_KEEP_ZIP:-0}" = "1" ] || rm -f "$ZIP"
fi
# python-sc2 looks for the lower-case directory name on Linux.
[ -e "$SC2/maps" ] || ln -s Maps "$SC2/maps"
for m in $MAPS; do
  [ -f "$SC2/Maps/$m.SC2Map" ] || { echo "map missing from the package: Maps/$m.SC2Map" >&2; exit 1; }
done

SC2PATH="$SC2" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$SRC" conda run --no-capture-output -n "$ENV_NAME" python - <<'PY'
import gym, nest_asyncio, openai, sc2
from sc2 import maps
from sc2_rl_agent.starcraftenv_test.utils.action_info import ActionDescriptions
n = len(dict(ActionDescriptions("Protoss").flattened_actions))
for m in ("AutomatonLE", "KairosJunctionLE", "CyberForestLE", "KingsCoveLE"):
    maps.get(m)
print(f"metaenv-starcraft2 ready: burnysc2 {sc2.__version__ if hasattr(sc2, '__version__') else ''} gym {gym.__version__} openai {openai.__version__}; {n} Protoss actions; 4 maps found")
PY
echo "StarCraft II benchmark is set up in $DATA"
