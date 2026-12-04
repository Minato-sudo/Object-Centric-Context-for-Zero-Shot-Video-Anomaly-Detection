#!/usr/bin/env bash
# All Ped2 stress-test runs: 3 conditions x {authors' context, ours}, 8-bit. Resumable (checkpointed).
#   python -m tools.make_stress && ./tools/run_stress.sh
set -u
cd "$(dirname "$0")/.."
for cond in ${*:-lowlight noise lowres}; do
  for ctx in authors tracked; do
    DATASET=ped2_$cond CONTEXT=$ctx ./tools/run_ped2.sh 8bit || exit 1
  done
done
echo "stress tests done"
