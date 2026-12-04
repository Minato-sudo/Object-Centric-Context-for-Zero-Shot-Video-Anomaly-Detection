#!/usr/bin/env bash
# Runs the C-ShT reproduction, one anomaly type at a time (the 11 single types whose mean
# the paper reports). Pause any time with ./tools/pause.sh (or Ctrl+C); run the same command
# again to resume from the exact segment it stopped on (every model answer is checkpointed).
# If a type crashes (out of memory, CUDA error ...) it is retried up to 3 times.
# Prepare the data first with tools/prepare_shanghai.py.
#
#   ./tools/run_shanghai.sh                 # 4-bit, results/benchmark
#   ./tools/run_shanghai.sh 8bit            # 8-bit, results/benchmark_8bit
#   ./tools/run_shanghai.sh 4bit falling car   # only these types, in this order
#   CONTEXT=tracked ./tools/run_shanghai.sh     # our object-centric context, results/benchmark_tracked
set -u
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
quant=${1:-4bit}; shift || true
types=${*:-car bicycle fighting throwing hand_truck running skateboarding falling jumping loitering motorcycle}
context=${CONTEXT:-authors}
bench=results/benchmark; [ "$quant" = 4bit ] || bench=results/benchmark_$quant
[ "$context" = authors ] || bench=${bench}_$context
mkdir -p $bench/logs
for t in $types; do
  out=$bench/results/shtech/$t/3/qwen_vllm_proposed_shtech_${t}_3.json
  if python -c "import json,sys; d=json.load(open('$out')); sys.exit(0 if d else 1)" 2>/dev/null; then
    echo "$t: already done, skipping"; continue
  fi
  echo "$t: running (log: $bench/logs/shtech_$t.log)"
  for attempt in 1 2 3; do
    python -m core.run_benchmark --data_root ~/datasets --dataset shtech --type $t \
      --quant $quant --context $context --out_dir $bench >> $bench/logs/shtech_$t.log 2>&1 && break
    [ $attempt = 3 ] && { echo "$t: failed 3 times, stopping (see the log); run again to resume"; exit 1; }
    echo "$t: crashed (attempt $attempt), resuming in 60s"; sleep 60
  done
  grep -E "best auc" $bench/logs/shtech_$t.log | tail -1
done
echo "done: $types"
