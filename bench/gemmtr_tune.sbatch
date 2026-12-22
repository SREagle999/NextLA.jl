#!/bin/bash
#SBATCH -J gemmtr_tune
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:40:00
#SBATCH -o bench/results/%x_%j.log
# One step of tuning the GEMMTR kernel: correctness first (bench/gemmtr_check.jl,
# CPU and GPU), then, only if it passes, the quick FP32 benchmark
# (gemmtr_quick.sbatch: results in bench/results/gemmtr_quick/NN_<label>/). The
# check's output is kept as check.log next to the benchmark's results.
# Submit with bench/gemmtr_submit.sh <label>, which runs it on a snapshot of the
# tree (so that later edits do not change what a queued job times), or from the
# NextLA.jl directory:
#   sbatch --export=ALL,QUICK_LABEL=<change> bench/gemmtr_tune.sbatch
set -eo pipefail
module load julia/1.12.6
command julia --project=bench -e 'using Pkg; Pkg.instantiate()'
CHECK=bench/results/gemmtr_check_${SLURM_JOB_ID}.log
command julia --project=bench bench/gemmtr_check.jl 2>&1 | tee "$CHECK"
bash bench/gemmtr_quick.sbatch
OUT=${GEMMTR_OUT:-$(ls -d bench/results/gemmtr_quick/[0-9][0-9]_* | tail -1)}
mv "$CHECK" "$OUT/check.log"
