#!/usr/bin/env bash
# Create the main environment `metaenv-main` (Python 3.12) and install this package into it.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if ! conda env list | awk '{print $1}' | grep -qx metaenv-main; then
  conda env create -f "$REPO/envs/main/environment.yml"
fi
conda run -n metaenv-main pip install --no-deps -e "$REPO"
conda run -n metaenv-main python -c "import metaenv, yaml, openai; print('metaenv-main ready: metaenv', metaenv.__version__)"
