#!/usr/bin/env bash
# Chờ 4 lượt curriculum chạy lại xong rồi tự động tổng hợp độ đo vào summary/.
# Dừng chờ khi log có "ALL FINISHED", hoặc khi launcher không còn chạy (bị kill/lỗi); khi đó vẫn tổng hợp phần có sẵn.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/../.venv-mango/bin/python"
cd "$ROOT"
LOG=logs/run_curriculum_p100.log
echo "$(date -u +%FT%TZ) watcher started" >> logs/watcher.log
gone=0
until grep -q "ALL FINISHED" "$LOG" 2>/dev/null; do
  if pgrep -f 'scripts/run_curriculum_p100.sh' > /dev/null; then gone=0; else gone=$((gone + 1)); fi
  [ "$gone" -ge 3 ] && { echo "$(date -u +%FT%TZ) launcher not running, summarizing what exists" >> logs/watcher.log; break; }
  sleep 120
done
rm -f summary/READY
"$PY" scripts/summarize_results.py >> logs/watcher.log 2>&1
echo "$(date -u +%FT%TZ) summary done" >> logs/watcher.log
date -u +%FT%TZ > summary/READY
