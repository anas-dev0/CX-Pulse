#!/bin/sh
# Maxbox data sessions, one day file at a time (memory-safe on the shared workspace)
cd "$(dirname "$0")/.." || exit 1
PY=~/.venvs/odc-hackathon/bin/python
for d in 2026-12-01 2026-12-03 2026-12-04 2026-12-05 2026-12-06 2026-12-07 2026-12-08; do
  [ -s "data/up_maxbox_$d.parquet" ] || $PY src/10_userplane.py maxbox 3 "$d" >> out/up_maxbox.log 2>&1
done
echo ALL_DONE >> out/up_maxbox.log
