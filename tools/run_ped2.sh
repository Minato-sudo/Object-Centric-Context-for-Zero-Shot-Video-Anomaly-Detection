#!/usr/bin/env bash
# UCSD Ped2 (not used in the paper), authors' unmodified script, multiple-keyword mode.
#   ./tools/run_ped2.sh 4bit 8bit
#   CONTEXT=tracked ./tools/run_ped2.sh 8bit    # our object-centric context, results/ped2_8bit_tracked
#   DATASET=ped2_lowlight ./tools/run_ped2.sh 8bit   # a stress-test copy (tools/make_stress.py)
set -u
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
type=bicycle-skateboarding-car
context=${CONTEXT:-authors}
dataset=${DATASET:-ped2}
for quant in ${*:-4bit}; do
  bench=results/${dataset}_$quant; [ $context = authors ] || bench=${bench}_$context; mkdir -p $bench/logs
  echo "$dataset $quant: running (log: $bench/logs/ped2.log)"
  python -m core.run_benchmark --data_root ~/datasets --dataset $dataset --type $type --multiple True \
    --quant $quant --context $context --out_dir $bench > $bench/logs/ped2.log 2>&1 || { echo "$dataset $quant: failed"; exit 1; }
  grep -E "best auc" $bench/logs/ped2.log | tail -1
  python -m core.run_benchmark --data_root ~/datasets --dataset $dataset --type $type --multiple True \
    --quant $quant --out_dir $bench --anomaly_detect False --grid_search False \
    --alpha 0.6 --beta 0.3 --gamma 0.1 --sigma 15 > $bench/logs/ped2_fixed.log 2>&1
  echo "fixed weights: $(grep 'Final AUC' $bench/logs/ped2_fixed.log)"
done
