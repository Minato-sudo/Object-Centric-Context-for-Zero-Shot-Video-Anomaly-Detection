#!/usr/bin/env bash
# Re-scores finished runs without the model: the fixed-weight evaluation of a tracked run, and the
# "hybrid" (baseline key-frame scores + tracked context scores), so the difference from the
# baseline is the context images alone. Both use the authors' saved score JSONs.
#
#   ./tools/eval_context.sh shtech results/benchmark results/benchmark_tracked results/shtech_hybrid
#   ./tools/eval_context.sh ped2 results/ped2_8bit results/ped2_8bit_tracked results/ped2_8bit_hybrid
#
# Logs: <tracked>/logs/fixed_<type>.log, <hybrid>/logs/{default,fixed}_<type>.log ("Final AUC").
set -e
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
dataset=$1 base=$2 tracked=$3 hybrid=$4
FIX="--grid_search False --alpha 0.6 --beta 0.3 --gamma 0.1 --sigma 15"
if [ $dataset = ped2 ]; then
  types="bicycle-skateboarding-car" extra="--multiple True"
else
  types="skateboarding running loitering car fighting motorcycle bicycle falling jumping throwing hand_truck" extra=""
fi
mkdir -p $tracked/logs $hybrid/logs
for t in $types; do
  J=results/$dataset/$t/3/qwen_vllm_proposed_${dataset}_${t}_3.json
  mkdir -p $hybrid/$(dirname $J)
  python3 -c "
import json, sys
b = json.load(open(sys.argv[1])); t = json.load(open(sys.argv[2]))
assert [x['video'] for x in b] == [x['video'] for x in t]
json.dump([dict(x, scores_wa=y['scores_wa'], scores_tc=y['scores_tc']) for x, y in zip(b, t)], open(sys.argv[3], 'w'))
" $base/$J $tracked/$J $hybrid/$J
  run() { python -m core.run_benchmark --data_root ~/datasets --dataset $dataset --type $t $extra --anomaly_detect False "$@"; }
  run --out_dir $tracked $FIX > $tracked/logs/fixed_$t.log 2>&1
  run --out_dir $hybrid > $hybrid/logs/default_$t.log 2>&1
  run --out_dir $hybrid $FIX > $hybrid/logs/fixed_$t.log 2>&1
  echo "$t: tracked fixed $(grep -o 'Final AUC: [0-9.]*' $tracked/logs/fixed_$t.log) | hybrid default $(grep -o 'Final AUC: [0-9.]*' $hybrid/logs/default_$t.log), fixed $(grep -o 'Final AUC: [0-9.]*' $hybrid/logs/fixed_$t.log)"
done
