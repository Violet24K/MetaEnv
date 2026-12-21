#!/usr/bin/env bash
# Run MetaEnv on all eight benchmarks, one after another, and print the table of scores.
#   bash scripts/run_all.sh                 # paper settings (hours to days, and API cost: see README)
#   bash scripts/run_all.sh --smoke         # 1-2 tasks per benchmark, smallest adaptation budget
#   BENCHMARKS="scienceworld tau2bench" bash scripts/run_all.sh --smoke
# Any further arguments are passed to `python -m metaenv.run`. A benchmark that fails does not stop the others.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
BENCHMARKS=${BENCHMARKS:-"webharbor androidworld officebench starcraft2 tau2bench scienceworld simuhome ebalfred"}
PY=${METAENV_MAIN_PYTHON:-"conda run --no-capture-output -n metaenv-main python"}
failed=()
for b in $BENCHMARKS; do
  echo "=================== $b"
  $PY -m metaenv.run --benchmark "$b" "$@" || failed+=("$b")
done
name=paper; for a in "$@"; do [ "$a" = "--smoke" ] && name=smoke; done
$PY -m metaenv.summary --name "$name"
if [ ${#failed[@]} -gt 0 ]; then echo "FAILED: ${failed[*]}"; exit 1; fi
