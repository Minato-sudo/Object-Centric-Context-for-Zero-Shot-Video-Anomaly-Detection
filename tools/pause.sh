#!/usr/bin/env bash
# Pauses a running benchmark (run_shanghai.sh / run_avenue.sh / run_ped2.sh, or a bare
# core.run_benchmark). Every model answer is checkpointed; run the same command again to
# resume from the segment it stopped on.
self_and_parents() { local p=$$; while [ "$p" -gt 1 ]; do echo $p; p=$(ps -o ppid= -p $p | tr -d ' '); done; }
skip=$(self_and_parents)
pids=$(pgrep -f "tools/run_(shanghai|avenue|ped2)\.sh|core\.run_benchmark" | grep -vxF "$skip")
[ -z "$pids" ] && { echo "nothing running"; exit 0; }
kill -TERM $pids 2>/dev/null
sleep 5
left=$(pgrep -f "core\.run_benchmark" | grep -vxF "$skip")
[ -n "$left" ] && kill -KILL $left 2>/dev/null
echo "paused"
