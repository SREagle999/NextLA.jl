#!/bin/bash
# Submit one GEMMTR tuning step (gemmtr_tune.sbatch: check, then quick bench) on
# a snapshot of the source tree, so that editing src/ while the job waits in the
# queue does not change what it times. Run from the NextLA.jl directory:
#   bash bench/gemmtr_submit.sh <label> [quick|sweep]
#     quick: the bench only, no check;  sweep: gemmtr_sweep.sbatch, every (regs, split)
# The snapshot and the results go to bench/results/gemmtr_quick/NN_<label>/
# (tree/ is the snapshot; data.csv, check.log, job.log the results).
set -e
LABEL=${1:?label}
SCRIPT=bench/gemmtr_tune.sbatch
[ "$2" = quick ] && SCRIPT=bench/gemmtr_quick.sbatch
[ "$2" = sweep ] && SCRIPT=bench/gemmtr_sweep.sbatch
ROOT=$(pwd)/bench/results/gemmtr_quick
mkdir -p "$ROOT"
NN=$(printf '%02d' $(( $(ls -d "$ROOT"/[0-9][0-9]_* 2>/dev/null | wc -l) + 1 )))
OUT="$ROOT/${NN}_${LABEL}"
TREE="$OUT/tree"
mkdir -p "$TREE/bench/results"
cp -r Project.toml src ext "$TREE/"
[ -f Manifest.toml ] && cp Manifest.toml "$TREE/"
cp bench/Project.toml bench/Manifest.toml bench/gemmtr_*.jl bench/gemmtr_*.sbatch "$TREE/bench/"
git rev-parse --short HEAD > "$OUT/commit.txt"
git diff HEAD --stat >> "$OUT/commit.txt" || true
sbatch --chdir="$TREE" --export=ALL,GEMMTR_OUT="$OUT",QUICK_LABEL="$LABEL" \
       -o "$TREE/bench/results/%x_%j.log" "$TREE/$SCRIPT"
echo "$OUT"
