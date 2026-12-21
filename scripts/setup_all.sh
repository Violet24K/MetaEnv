#!/usr/bin/env bash
# Set up the main environment and every benchmark (environments, upstream sources, data).
#   bash scripts/setup_all.sh                      # all eight
#   bash scripts/setup_all.sh scienceworld tau2bench
# Each benchmark's script is independent; see docs/benchmarks/<benchmark>.md for its system requirements.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ALL=(webharbor androidworld officebench starcraft2 tau2bench scienceworld simuhome ebalfred)
[ $# -gt 0 ] && ALL=("$@")
bash "$REPO/scripts/setup/main.sh" || exit 1
failed=()
for b in "${ALL[@]}"; do
  echo "=== setup: $b"
  bash "$REPO/scripts/setup/$b.sh" || failed+=("$b")
done
if [ ${#failed[@]} -gt 0 ]; then echo "setup FAILED for: ${failed[*]}"; exit 1; fi
echo "setup finished for: ${ALL[*]}"
