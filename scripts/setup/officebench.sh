#!/usr/bin/env bash
# Set up OfficeBench for MetaEnv. Idempotent; no sudo. Needs: git, conda, and a docker daemon the user can reach.
#
#   1. conda env metaenv-officebench (Python 3.12.16, envs/officebench/requirements.lock.txt): the host side
#   2. upstream source at the pinned commit -> $METAENV_DATA/officebench/source (unmodified)
#   3. docker image metaenv-officebench:1.0 (ubuntu 22.04, LibreOffice, tesseract; about 4.5 GB): the task container
#
# Environment: METAENV_DATA (default <repository>/data), METAENV_OFFICEBENCH_IMAGE (default metaenv-officebench:1.0).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${METAENV_DATA:-$REPO/data}/officebench"
ENVDIR="$REPO/envs/officebench"
ENV_NAME=metaenv-officebench
IMAGE="${METAENV_OFFICEBENCH_IMAGE:-metaenv-officebench:1.0}"
UPSTREAM=https://github.com/zlwang-cs/OfficeBench
COMMIT=b978b808667c32b52ce19a67ce1def1de9ae02b7

for tool in git conda docker; do
    command -v "$tool" >/dev/null || { echo "error: $tool is not on PATH" >&2; exit 1; }
done
docker info >/dev/null 2>&1 || { echo "error: cannot reach the docker daemon (is the user in the docker group?)" >&2; exit 1; }

echo "== 1/3 conda env $ENV_NAME"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "exists; checking the pinned packages"
    PYTHONNOUSERSITE=1 conda run --no-capture-output -n "$ENV_NAME" python -m pip install -q -r "$ENVDIR/requirements.lock.txt"
else
    PYTHONNOUSERSITE=1 conda env create -q -y -f "$ENVDIR/environment.yml"
fi

echo "== 2/3 upstream source at ${COMMIT:0:7} -> $DATA/source"
mkdir -p "$DATA"
[ -d "$DATA/source/.git" ] || git clone -q "$UPSTREAM" "$DATA/source"
if [ "$(git -C "$DATA/source" rev-parse HEAD)" != "$COMMIT" ]; then
    git -C "$DATA/source" fetch -q origin "$COMMIT" 2>/dev/null || git -C "$DATA/source" fetch -q origin
    git -C "$DATA/source" checkout -q "$COMMIT"
fi
# Upstream's environment creates these three (possibly empty) directories in a task's testbed the first time the
# task is run. Creating them here means that a run never writes into the data directory.
for t in "$DATA"/source/tasks/*/; do
    mkdir -p "$t/testbed/data" "$t/testbed/emails" "$t/testbed/calendar"
done
n=$(find "$DATA/source/tasks" -path '*/subtasks/*.json' | wc -l)
[ "$n" -eq 300 ] || { echo "error: expected 300 subtask files, found $n" >&2; exit 1; }

echo "== 3/3 docker image $IMAGE"
if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "exists"
else
    CTX="$(mktemp -d)"
    trap 'rm -rf "$CTX"' EXIT
    cp "$ENVDIR/Dockerfile" "$ENVDIR/image-requirements.lock.txt" "$CTX/"
    cp "$DATA/source/docker/docker.gitignore" "$CTX/docker.gitignore"
    docker build -t "$IMAGE" "$CTX"
fi
docker run --rm "$IMAGE" python3 -c "import openpyxl, docx, fitz, PyPDF2, pytesseract, icalendar; print('image ok')"

echo "OfficeBench is set up: env $ENV_NAME, source $DATA/source, image $IMAGE"
