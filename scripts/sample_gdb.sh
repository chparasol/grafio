#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "Usage: $0 <pid> [interval_seconds] [sample_count]"
  echo "Example: $0 423613 60 10"
  exit 1
fi

pid="$1"
interval="${2:-60}"
sample_count="${3:-10}"

if ! [[ "$pid" =~ ^[0-9]+$ ]]; then
  echo "Invalid pid: $pid"
  exit 1
fi

if ! [[ "$interval" =~ ^[0-9]+$ ]] || [[ "$interval" -le 0 ]]; then
  echo "Invalid interval_seconds: $interval"
  exit 1
fi

if ! [[ "$sample_count" =~ ^[0-9]+$ ]] || [[ "$sample_count" -le 0 ]]; then
  echo "Invalid sample_count: $sample_count"
  exit 1
fi

if ! kill -0 "$pid" 2>/dev/null; then
  echo "Process $pid is not running"
  exit 1
fi

timestamp="$(date +%Y%m%d-%H%M%S)"
out="gdb-samples-pid${pid}-${timestamp}.txt"

echo "Writing samples to $out"
echo "pid=$pid interval=${interval}s count=$sample_count" >> "$out"

for ((i = 1; i <= sample_count; ++i)); do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "===== sample $i at $(date '+%F %T') pid=$pid process-exited =====" >> "$out"
    break
  fi

  echo "===== sample $i at $(date '+%F %T') pid=$pid =====" >> "$out"
  gdb -p "$pid" \
    -ex "set pagination off" \
    -ex "thread apply all bt" \
    -ex detach \
    -ex quit >> "$out" 2>&1

  if [[ "$i" -lt "$sample_count" ]]; then
    sleep "$interval"
  fi
done

echo "Done. Output: $out"
