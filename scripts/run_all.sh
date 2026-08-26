#!/bin/bash
# Run src/run.py for a list of corpora until every unit is cached.
# Usage: scripts/run_all.sh [--seed N] [--cap] [--dispersion] corpus1 corpus2 ...
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
FLAGS=(); DSS=()
for a in "$@"; do case "$a" in --*) FLAGS+=("$a");; [0-9]*) FLAGS+=("$a");; *) DSS+=("$a");; esac; done
for ds in "${DSS[@]}"; do
  echo "=== $ds ${FLAGS[*]} $(date)"
  for i in $(seq 1 40); do
    out=$($PY src/run.py "$ds" "${FLAGS[@]}" 2>&1); echo "$out"
    echo "$out" | grep -q ALL_DONE && break
    echo "$out" | grep -q Traceback && break
  done
done
echo "=== DONE $(date)"
