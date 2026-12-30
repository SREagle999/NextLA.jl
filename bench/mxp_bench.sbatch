#!/bin/bash
#SBATCH -J mxp_bench
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -o bench/results/%x_%j.log
# Mixed-precision routines against cuBLAS GEMM (bench/mxp_bench.jl).
# Submit from the NextLA.jl directory:  sbatch bench/mxp_bench.sbatch
set -e
module load julia/1.12.6
export BENCH_CSV=${BENCH_CSV:-bench/results/mxp_${SLURM_JOB_ID}.csv}
command julia --project=bench -e 'using Pkg; Pkg.instantiate()'
command julia --project=bench bench/mxp_bench.jl
