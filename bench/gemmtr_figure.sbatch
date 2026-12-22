#!/bin/bash
#SBATCH -J gemmtr_figure
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH -o bench/results/%x_%j.log
# GEMMTR runtime-ratio figures in the style of symm_figure.sbatch, one element
# type per job (BENCH_TYPES, default Float32), op(A) n×256 (rectangle) and n×n
# (square), trans NT, TN, NN:
#   gemmtr_figure_<T>_<job>.svg          vs cuBLAS SYRKX (NT, TN; Float16, which has
#                                        no SYRKX: vs cuBLAS GEMM with FP32 accum.)
#   gemmtr_figure_vs_gemm_<T>_<job>.svg  vs cuBLAS GEMM of the full C (Float16: FP16
#                                        GEMM, i.e. FP16 accumulation)
# Cases that do not fit in GPU memory (Float64, square, n = 32768) show as "–".
# Submit from the NextLA.jl directory, e.g. for all three:
#   for T in Float16 Float32 Float64; do sbatch --export=ALL,BENCH_TYPES=$T bench/gemmtr_figure.sbatch; done
set -e
module load julia/1.12.6
T=${BENCH_TYPES:-Float32}
export BENCH_TYPES=$T
export BENCH_SIZES=256,512,1024,2048,4096,8192,16384,32768
export BENCH_TRANS=NT,TN,NN
export BENCH_BCOLS=256,n
export BENCH_NAIVE=0
export BENCH_CSV=bench/results/gemmtr_figure_${T}_${SLURM_JOB_ID}.csv
command julia --project=bench -e 'using Pkg; Pkg.instantiate()'
command julia --project=bench bench/gemmtr_bench.jl
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
PLOT_TYPE=$T command julia --startup-file=no bench/symm_plot.jl "$BENCH_CSV" \
    bench/results/gemmtr_figure_${T}_${SLURM_JOB_ID}.svg "$GPU"
PLOT_TYPE=$T PLOT_BASELINE="cuBLAS GEMM" command julia --startup-file=no bench/symm_plot.jl "$BENCH_CSV" \
    bench/results/gemmtr_figure_vs_gemm_${T}_${SLURM_JOB_ID}.svg "$GPU"
