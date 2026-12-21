#!/usr/bin/env bash
# Set up the WebHarbor benchmark (host-run site mirrors, no Docker).
#
#   bash scripts/setup/webharbor.sh                 # environment + source + the 56 sites of the paper (about 8 GB)
#   bash scripts/setup/webharbor.sh --smoke         # environment + source + the two sites of the smoke run (minutes)
#   bash scripts/setup/webharbor.sh gov_uk amazon   # environment + source + the named sites
#   bash scripts/setup/webharbor.sh --no-sites      # environment + source only
#
# 1. conda environment `metaenv-webharbor` (Python 3.12.16) with the pinned packages of envs/webharbor/
# 2. headless Chromium for browser-use (`playwright install chromium`, into Playwright's own cache directory)
# 3. WebHarbor source at the pinned commit              -> $METAENV_DATA/webharbor/source
# 4. per site: assets from the Hugging Face dataset at the revision pinned by upstream (.assets-revision), then
#    the seed database (`instance_seed/`), built with upstream's seed_data.py where the archive does not ship one
#
# Idempotent: finished steps and prepared sites are skipped. Needs conda and git. No sudo.
# If Chromium does not start because system libraries are missing, see docs/benchmarks/webharbor.md.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${METAENV_DATA:-$REPO/data}/webharbor"
ENV_NAME="metaenv-webharbor"
UPSTREAM_URL="https://github.com/aiming-lab/WebHarbor.git"
UPSTREAM_COMMIT="f344d92ff1b7d15cb9e7875f33640104b8034124"
# Upstream pins its Hugging Face assets in source/.assets-revision; this is the value at UPSTREAM_COMMIT.
ASSETS_REPO="ChilleD/WebHarbor"
ASSETS_REVISION="50542ca9ed1e3274d96235b8fe121b9a89d6dfb6"

MODE="paper"
SITES=()
for a in "$@"; do
  case "$a" in
    --smoke) MODE="smoke" ;;
    --no-sites) MODE="none" ;;
    -h|--help) sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*) echo "unknown argument: $a" >&2; exit 2 ;;
    *) MODE="named"; SITES+=("$a") ;;
  esac
done
for tool in conda git; do
  command -v "$tool" >/dev/null || { echo "missing required tool: $tool" >&2; exit 1; }
done
mkdir -p "$DATA"
run_in_env() { PYTHONNOUSERSITE=1 conda run --no-capture-output -n "$ENV_NAME" "$@"; }

echo "== [1/4] conda environment $ENV_NAME"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda env create -f "$REPO/envs/webharbor/environment.yml"
fi
# --no-deps is required: see the header of the lock file.
run_in_env python -m pip install --no-user -q --no-deps -r "$REPO/envs/webharbor/requirements.lock.txt"

echo "== [2/4] Chromium for browser-use"
run_in_env python -m playwright install chromium

echo "== [3/4] WebHarbor source @ ${UPSTREAM_COMMIT:0:7}"
SRC="$DATA/source"
if [ ! -d "$SRC/.git" ]; then
  git init -q "$SRC"
  git -C "$SRC" remote add origin "$UPSTREAM_URL"
fi
if [ "$(git -C "$SRC" rev-parse -q --verify HEAD 2>/dev/null || true)" != "$UPSTREAM_COMMIT" ]; then
  # only the pinned commit, without history (about 0.8 GB)
  git -C "$SRC" fetch -q --depth 1 origin "$UPSTREAM_COMMIT" 2>/dev/null || git -C "$SRC" fetch -q origin
  git -C "$SRC" checkout -q --detach "$UPSTREAM_COMMIT"
fi
pinned="$(awk '/^revision:/ {print $2}' "$SRC/.assets-revision")"
if [ "$pinned" != "$ASSETS_REVISION" ]; then
  echo "source/.assets-revision pins $pinned, expected $ASSETS_REVISION ($ASSETS_REPO)" >&2
  exit 1
fi

case "$MODE" in
  paper) mapfile -t SITES < "$REPO/splits/webharbor/pool.txt" ;;
  smoke) mapfile -t SITES < <(run_in_env python -c "
import json, sys
s = json.load(open(sys.argv[1]))
print('\n'.join(s['source'] + s['target']))" "$REPO/splits/webharbor/smoke.json") ;;
esac

echo "== [4/4] sites: ${#SITES[@]} (assets: $ASSETS_REPO @ ${ASSETS_REVISION:0:7})"
failed=()
for s in ${SITES[@]+"${SITES[@]}"}; do
  d="$SRC/sites/$s"
  [ -d "$d" ] || { echo "FAIL $s: not a site of the pinned source" >&2; failed+=("$s"); continue; }
  if [ -f "$d/.metaenv-prepared" ] && ls "$d"/instance_seed/*.db >/dev/null 2>&1; then
    echo "OK   $s (already prepared)"
    continue
  fi
  # fetch_assets.sh calls the `hf` CLI and python3 of the active environment.
  (cd "$SRC" && run_in_env bash scripts/fetch_assets.sh "$s") \
    || echo "WARN $s: asset fetch failed (some sites have no archive)"
  if ! ls "$d"/instance_seed/*.db >/dev/null 2>&1; then
    # As in the upstream Dockerfile: a deterministic seed, frozen as instance_seed/.
    (cd "$d" && PYTHONHASHSEED=0 run_in_env python seed_data.py >/dev/null)
    mkdir -p "$d/instance_seed" && cp "$d"/instance/*.db "$d/instance_seed/" 2>/dev/null || true
  fi
  n=$(ls "$d"/instance_seed/*.db 2>/dev/null | wc -l)
  if [ "$n" = 1 ]; then
    rm -f "$SRC"/sites/.cache/tarballs/*/"$s".tar.gz   # extracted into sites/$s: do not keep both
    touch "$d/.metaenv-prepared"
    echo "OK   $s"
  else
    echo "FAIL $s: expected 1 seed database in sites/$s/instance_seed, found $n" >&2
    failed+=("$s")
  fi
done

run_in_env python - <<'PY'
import browser_use, flask, openai, playwright, sqlalchemy
from importlib.metadata import version
print("metaenv-webharbor ready: browser-use", version("browser-use"), "playwright", version("playwright"),
      "openai", openai.__version__, "Flask", version("flask"), "SQLAlchemy", sqlalchemy.__version__)
PY
if [ "${#failed[@]}" -gt 0 ]; then
  echo "sites that could not be prepared: ${failed[*]}" >&2
  exit 1
fi
echo "WebHarbor benchmark is set up in $DATA"
