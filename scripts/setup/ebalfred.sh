#!/usr/bin/env bash
# Set up EB-ALFRED (EmbodiedBench, AI2-THOR 2.1.0) for MetaEnv. Idempotent; no sudo. Needs: conda, git, internet.
#
#   1. conda env metaenv-ebalfred: Python 3.9.23 and the pinned packages of envs/ebalfred/requirements.lock.txt
#      (ai2thor==2.1.0 with the old Flask stack; no torch, no Habitat, none of upstream's install.sh)
#   2. EmbodiedBench at the pinned commit            -> $METAENV_DATA/ebalfred/EmbodiedBench   (installed with pip -e)
#   3. the EB-ALFRED dataset (Hugging Face, pinned)  -> .../EmbodiedBench/embodiedbench/envs/eb_alfred/data/json_2.1.0
#   4. the AI2-THOR 2.1.0 simulator build (390 MB)   -> $METAENV_DATA/ebalfred/ai2thor        (not ~/.ai2thor)
#   5. an Xvfb, if the machine has none on PATH: the distribution's package unpacked without root
#                                                    -> $METAENV_DATA/ebalfred/xvfb
#   6. checks: our split files against the pinned upstream task list; an Xvfb starts
#
# METAENV_DATA defaults to <repository>/data. Disk: about 2.3 GB (env 0.75, dataset 0.55, simulator 0.8, source 0.2).
# System packages this script cannot install are listed in docs/benchmarks/ebalfred.md.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${METAENV_DATA:-$REPO/data}/ebalfred"
ENVDIR="$REPO/envs/ebalfred"
ENV_NAME=metaenv-ebalfred
EB_URL=https://github.com/EmbodiedBench/EmbodiedBench.git
EB_COMMIT=9be4e980e9cd6bcb38373cd4aab7c32724bdd401      # 2026-05-30
DS_URL=https://huggingface.co/datasets/EmbodiedBench/EB-ALFRED
DS_COMMIT=af55cc721725ed058830fd7a8aee66c1f69efbaa

command -v conda >/dev/null || { echo "error: conda is not on PATH" >&2; exit 1; }
command -v git >/dev/null || { echo "error: git is not on PATH" >&2; exit 1; }
export PYTHONNOUSERSITE=1
mkdir -p "$DATA"
py() { conda run --no-capture-output -n "$ENV_NAME" python "$@"; }

echo "== 1/6 conda env $ENV_NAME"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "exists; checking the pinned packages"
    py -m pip install -q -r "$ENVDIR/requirements.lock.txt"
else
    conda env create -q -y -f "$ENVDIR/environment.yml"
fi

echo "== 2/6 EmbodiedBench at $EB_COMMIT"
SRC="$DATA/EmbodiedBench"
[ -d "$SRC/.git" ] || git clone -q "$EB_URL" "$SRC"
git -C "$SRC" cat-file -e "$EB_COMMIT^{commit}" 2>/dev/null || git -C "$SRC" fetch -q origin
git -C "$SRC" checkout -q "$EB_COMMIT"
# upstream's top-level package has no __init__.py, so the default editable install finds no package; the compat
# mode puts the checkout itself on the path
py -m pip install -q --no-deps --config-settings editable_mode=compat -e "$SRC"

echo "== 3/6 EB-ALFRED dataset at $DS_COMMIT (527 MB)"
DS="$SRC/embodiedbench/envs/eb_alfred/data/json_2.1.0"
[ -d "$DS/.git" ] || git clone -q "$DS_URL" "$DS"
git -C "$DS" cat-file -e "$DS_COMMIT^{commit}" 2>/dev/null || git -C "$DS" fetch -q origin
git -C "$DS" checkout -q "$DS_COMMIT"

echo "== 4/6 AI2-THOR 2.1.0 simulator build"
AI2THOR_HOME="$DATA/ai2thor" PYTHONPATH="$REPO" py "$REPO/metaenv/benchmarks/ebalfred/runner.py" --fetch-simulator

echo "== 5/6 Xvfb"
if command -v Xvfb >/dev/null; then
    echo "found on PATH: $(command -v Xvfb)"
elif [ -x "$DATA/xvfb/usr/bin/Xvfb" ]; then
    echo "already unpacked: $DATA/xvfb/usr/bin/Xvfb"
elif command -v apt-get >/dev/null && command -v dpkg >/dev/null; then
    # no root: download the package file and unpack it; it uses the X and Mesa libraries of the system
    mkdir -p "$DATA/xvfb/deb"
    (cd "$DATA/xvfb/deb" && apt-get download xvfb && dpkg -x xvfb_*.deb "$DATA/xvfb")
    echo "unpacked: $DATA/xvfb/usr/bin/Xvfb"
else
    echo "warning: no Xvfb and no apt-get to fetch one. Install Xvfb with your package manager, or set display.number" >&2
    echo "         in configs/ebalfred.yaml to a running X server. See docs/benchmarks/ebalfred.md." >&2
fi

echo "== 6/6 checks"
TMP="$(mktemp -d)"
py "$REPO/metaenv/benchmarks/ebalfred/make_split.py" "$SRC" "$TMP" >/dev/null
for f in scenes dev test trial48 smoke_dev smoke_trial smoke_test; do
    cmp -s "$TMP/$f.json" "$REPO/splits/ebalfred/$f.json" || { echo "error: splits/ebalfred/$f.json does not match the pinned upstream task list" >&2; exit 1; }
done
rm -rf "$TMP"
echo "split files match the pinned upstream task list"
py "$REPO/metaenv/benchmarks/ebalfred/display.py" --check "$DATA"

echo "EB-ALFRED is set up: env $ENV_NAME, data in $DATA"
