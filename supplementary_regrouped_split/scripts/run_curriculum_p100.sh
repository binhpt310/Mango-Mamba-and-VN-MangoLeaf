#!/usr/bin/env bash
# Chạy lại 4 seed curriculum song song, patience 100 = không dừng sớm (đủ 100 epoch, lấy mô hình có val loss thấp nhất).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/../.venv-mango/bin/python"
cd "$ROOT"
printf '%s\n' 42 123 2024 3333 | xargs -P 4 -L 1 bash -c 'CUDA_VISIBLE_DEVICES=0 "$0" scripts/run_vn_resplit.py --arm curriculum --seed "$1" --patience 100 && echo "DONE curriculum $1" || echo "FAIL curriculum $1"' "$PY"
echo "ALL FINISHED $(date -u +%FT%TZ)"
