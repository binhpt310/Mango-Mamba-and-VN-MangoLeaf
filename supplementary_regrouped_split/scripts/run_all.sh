#!/usr/bin/env bash
# Tối đa hai lượt huấn luyện chạy song song trên GPU 0. Thứ tự: curriculum + scratch cho từng seed, .
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/../.venv-mango/bin/python"
cd "$ROOT"
{
  for s in 42 123 2024 3333; do echo "curriculum $s"; echo "scratch $s"; done
} | xargs -P 2 -L 1 bash -c 'CUDA_VISIBLE_DEVICES=0 "$0" scripts/run_vn_resplit.py --arm "$1" --seed "$2" && echo "DONE $1 $2" || echo "FAIL $1 $2"' "$PY"
echo "ALL FINISHED $(date -u +%FT%TZ)"
