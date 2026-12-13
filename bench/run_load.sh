#!/usr/bin/env bash
# Runs the closed-loop load test at several concurrency levels against a running API
# and writes reports/load/summary.md. Usage: ./bench/run_load.sh [host]
set -euo pipefail
HOST=${1:-http://localhost:8000}
mkdir -p reports/load
for u in 1 5 10 20; do
  locust -f bench/locustfile.py --host "$HOST" --headless -u $u -r $u -t 30s \
    --csv reports/load/u$u --only-summary > /dev/null 2>&1
done
python bench/summarize_load.py
