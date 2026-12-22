#!/bin/bash
#SBATCH -J gemmtr_sweep
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o bench/results/%x_%j.log
# FP32 sweep of GEMMTR_KERNEL!'s (regs, split) per case (bench/gemmtr_sweep.jl).
# Submit with bench/gemmtr_submit.sh <label> sweep; results in GEMMTR_OUT.
set -e
module load julia/1.12.6
OUT=${GEMMTR_OUT:-bench/results/gemmtr_sweep_${SLURM_JOB_ID}}
mkdir -p "$OUT"
command julia --project=bench -e 'using Pkg; Pkg.instantiate()'
SWEEP_CSV="$OUT/sweep.csv" command julia --project=bench bench/gemmtr_sweep.jl
LOG="bench/results/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log"
if [ -f "$LOG" ]; then mv "$LOG" "$OUT/job.log"; fi
