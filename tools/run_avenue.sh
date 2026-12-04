#!/usr/bin/env bash
# Runs the C-Avenue reproduction, one anomaly type at a time. Safe to stop (Ctrl+C) and
# re-run: a type whose score file is complete is skipped. A type stopped half-way
# restarts from its first video, because the authors' script saves only at the end.
#
#   ./tools/run_avenue.sh              # 4-bit, results/benchmark
#   ./tools/run_avenue.sh 8bit         # 8-bit, results/benchmark_8bit
#   ./tools/run_avenue.sh 8bit too_close running   # only these types, in this order
set -u
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
quant=${1:-4bit}; shift || true
types=${*:-bicycle running throwing too_close dancing}
bench=results/benchmark; [ "$quant" = 4bit ] || bench=results/benchmark_$quant
mkdir -p $bench/logs
for t in $types; do
  out=$bench/results/avenue/$t/3/qwen_vllm_proposed_avenue_${t}_3.json
  if python -c "import json,sys; d=json.load(open('$out')); sys.exit(0 if d else 1)" 2>/dev/null; then
    echo "$t: already done, skipping"; continue
  fi
  echo "$t: running (log: $bench/logs/avenue_$t.log)"
  python -m core.run_benchmark --data_root ~/datasets --dataset avenue --type $t \
    --quant $quant --out_dir $bench > $bench/logs/avenue_$t.log 2>&1 || { echo "$t: failed or stopped"; exit 1; }
  grep -E "best auc" $bench/logs/avenue_$t.log | tail -1
done
echo "done: $types"
