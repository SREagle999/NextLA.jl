#!/bin/bash
#SBATCH -J gemmtr_quick
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -o bench/results/%x_%j.log
# Quick FP32 GEMMTR check while tuning the kernel: n = 512, 1024, 2048 only,
# trans NT, TN, NN, k = 256 and k = n. gemmtr_bench.jl times cuBLAS GEMM (full C)
# and cuBLAS SYRKX (NT, TN) in the same run; score runs with gemmtr_compare.jl.
# Submit with bench/gemmtr_submit.sh, which runs it on a snapshot of the tree, or
# from the NextLA.jl directory, naming the change being tested:
#   sbatch --export=ALL,QUICK_LABEL=something bench/gemmtr_quick.sbatch
# Results land in bench/results/gemmtr_quick/NN_<label>/ (NN counts up):
#   data.csv  job.log
set -e
module load julia/1.12.6
# GEMMTR_OUT (set by gemmtr_submit.sh) names the results directory.
QUICK_ROOT=bench/results/gemmtr_quick
if [ -z "$GEMMTR_OUT" ]; then
    mkdir -p "$QUICK_ROOT"
    NN=$(printf '%02d' $(( $(ls -d "$QUICK_ROOT"/[0-9][0-9]_* 2>/dev/null | wc -l) + 1 )))
    GEMMTR_OUT="$QUICK_ROOT/${NN}_${QUICK_LABEL:-job${SLURM_JOB_ID}}"
fi
OUT="$GEMMTR_OUT"
mkdir -p "$OUT"
export BENCH_SIZES=512,1024,2048
export BENCH_TYPES=Float32
export BENCH_TRANS=NT,TN,NN
export BENCH_BCOLS=256,n
export BENCH_NAIVE=${BENCH_NAIVE:-1}
export BENCH_CSV="$OUT/data.csv"
command julia --project=bench -e 'using Pkg; Pkg.instantiate()'
command julia --project=bench bench/gemmtr_bench.jl
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm --format=csv,noheader > "$OUT/gpu.txt" || true
LOG="bench/results/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log"
if [ -f "$LOG" ]; then mv "$LOG" "$OUT/job.log"; fi
