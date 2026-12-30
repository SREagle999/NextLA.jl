# Time GEMMTR_KERNEL! at every forced (regs, split) per case, to set its plan
# (_tiled_plan) from measurements. FP32, uplo = 'L', beta = 0.
#
#   julia --project=bench bench/gemmtr_sweep.jl       (on a GPU node)
#
#   SWEEP_CSV   output file   (bench/results/gemmtr_sweep_<time>.csv)
# Prints, per case, the default plan's time and the best (regs, split) found.
using NextLA, CUDA, Printf
using Dates: now, format

const CSV = get(ENV, "SWEEP_CSV") do
    joinpath(@__DIR__, "results", "gemmtr_sweep_$(format(now(), "yyyymmdd_HHMMSS")).csv")
end
const CASES = [(t, n, k) for t in ("NT", "TN")
               for (n, k) in ((512, 256), (512, 512), (512, 4096), (1024, 256), (1024, 1024),
                              (1024, 4096), (2048, 256), (2048, 2048), (4096, 256), (4096, 4096))]
const CONFIGS = [(R, P) for R in (2, 4, 8) for P in (1, 2, 4, 8, 16)]

function tmin(f; seconds = 0.3)
    f(); CUDA.synchronize()
    best, start, cnt = Inf, time_ns(), 0
    while cnt < 3 || (time_ns() - start < seconds * 1e9 && cnt < 100)
        t = time_ns(); f(); CUDA.synchronize()
        best = min(best, (time_ns() - t) / 1e9); cnt += 1
    end
    return best
end

function main()
    println("GPU: ", CUDA.name(CUDA.device()))
    mkpath(dirname(abspath(CSV)))
    open(CSV, "w") do io
        println(io, "trans,n,k,regs,split,min_s,gflops,default")
        for (trans, n, k) in CASES
            ta, tb = trans[1], trans[2]
            CUDA.seed!(1)
            A = ta == 'N' ? CUDA.rand(Float32, n, k) : CUDA.rand(Float32, k, n)
            B = tb == 'N' ? CUDA.rand(Float32, k, n) : CUDA.rand(Float32, n, k)
            C = CUDA.zeros(Float32, n, n)
            flops = 1.0 * n * (n + 1) * k
            tg = tmin(() -> CUDA.CUBLAS.gemm!(ta, tb, 1f0, A, B, 0f0, C))
            plan = NextLA._tiled_plan(CUDA.CUDABackend(), NextLA.TriangleC{true}(), Float32, n, n, k)
            td = tmin(() -> NextLA.gemmtr!('L', ta, tb, 1f0, A, B, 0f0, C))
            println(io, join((trans, n, k, plan..., td, flops / td / 1e9, 1), ','))
            best = (Inf, 0, 0)
            for (R, P) in CONFIGS
                cld(k, NextLA.TILE_WG) >= P || continue
                t = tmin(() -> NextLA.GEMMTR_KERNEL!('L', ta, tb, 1f0, A, B, 0f0, C; regs = R, split = P))
                println(io, join((trans, n, k, R, P, t, flops / t / 1e9, 0), ','))
                t < best[1] && (best = (t, R, P))
            end
            flush(io)
            # % of GEMM: triangle GFLOP/s over GEMM's full-C GFLOP/s.
            pg(t) = round(Int, 100 * (flops / t) / (2.0 * n^2 * k / tg))
            @printf("%s n=%5d k=%5d  default %s %3d%%   best regs=%d split=%2d %3d%%  (x%.2f)\n",
                    trans, n, k, plan, pg(td), best[2], best[3], pg(best[1]), td / best[1])
            foreach(CUDA.unsafe_free!, (A, B, C))
        end
    end
    println("Saved ", CSV)
end

main()
