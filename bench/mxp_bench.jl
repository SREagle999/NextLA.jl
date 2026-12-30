# Speed and accuracy of the mixed-precision routines on CUDA, against cuBLAS GEMM.
#
#   julia --project=bench bench/mxp_bench.jl       (on a GPU node)
#
# Settings, as environment variables:
#   BENCH_SIZES    n for square problems   (1024,2048,4096,8192)
#   BENCH_OPS      symm, gemm, syrk and/or dense   (symm,gemm,syrk,dense)
#                    symm   symm!(…, A::SymmMixedPrec, …)
#                    gemm   recgemm!(…, C::FullMixedPrec)
#                    syrk   recsyrk!(…, C::SymmMixedPrec)
#                    dense  symm! and gemmtr! on dense FP16 operands, against
#                           cublasGemmEx on the same operands with FP32 accumulation
#   BENCH_LADDERS  precisions of the containers, off-diagonal blocks first
#                  (Float32/Float32,Float16/Float32,Float16/Float16/Float32)
#   BENCH_SECONDS  sampling time per row   (0.4)
#   BENCH_CSV      output file             (bench/results/mxp_<time>.csv)
#
# GFLOP/s: 2n³, and n²(n+1) for a triangle (syrk, gemmtr!). err is relative to a Float64
# product with the unrounded operands, on 64 columns of C (the stored triangle's part for
# a triangle), so it counts the rounding of A or C into the container.
#
using NextLA, NextLA.MixedPrecision, CUDA, LinearAlgebra, Printf, Random
using Dates: now, format
const CUBLAS = CUDA.CUBLAS

_list(key, default) = String.(strip.(split(get(ENV, key, default), ',')))
const SIZES   = parse.(Int, _list("BENCH_SIZES", "1024,2048,4096,8192"))
const OPS     = _list("BENCH_OPS", "symm,gemm,syrk,dense")
const LADDERS = _list("BENCH_LADDERS", "Float32/Float32,Float16/Float32,Float16/Float16/Float32")
const SECONDS = parse(Float64, get(ENV, "BENCH_SECONDS", "0.4"))
const CSV     = get(ENV, "BENCH_CSV") do
    joinpath(@__DIR__, "results", "mxp_$(format(now(), "yyyymmdd_HHMMSS")).csv")
end

precisions(ladder) = DataType[getfield(Base, Symbol(t)) for t in split(ladder, '/')]

# Fastest call in seconds. The container routines launch from several tasks, each with its
# own CUDA stream, so waiting for this task's stream alone would stop the clock early.
function sample(f)
    f(); CUDA.device_synchronize()
    best, count, start = Inf, 0, time_ns()
    while count < 3 || (time_ns() - start < SECONDS * 1e9 && count < 200)
        t = time_ns()
        f()
        CUDA.device_synchronize()
        best = min(best, (time_ns() - t) / 1e9)
        count += 1
    end
    return best
end

# C = X * Y through cublasGemmEx, accumulating in Float32.
function gemm_ex!(X, Y, C)
    m, n = size(C)
    CUBLAS.cublasGemmEx(CUBLAS.handle(), 'N', 'N', m, n, size(X, 2),
        CuRef{Float32}(1f0), X, eltype(X), stride(X, 2), Y, eltype(Y), stride(Y, 2),
        CuRef{Float32}(0f0), C, eltype(C), stride(C, 2),
        CUBLAS.CUBLAS_COMPUTE_32F, CUBLAS.CUBLAS_GEMM_DEFAULT)
    return C
end

fro(X) = sqrt(sum(abs2, X))

# Relative error of C[:, cols] against the Float64 X * Y[:, cols].
function relerr(C, X, Y, cols; triangle)
    J = CuArray(cols)
    D = Float64.(C[:, J])
    ref = Float64.(X) * Float64.(Y[:, J])
    if triangle
        keep = (1:size(D, 1)) .>= J'
        D, ref = D .* keep, ref .* keep
    end
    return fro(D .- ref) / fro(ref)
end

function row(io, op, ladder, n, routine, seconds, gemm_seconds, err; triangle = false)
    flops = triangle ? 1.0 * n^2 * (n + 1) : 2.0 * n^3
    rate = 100 * (flops / seconds) / (2.0 * n^3 / gemm_seconds)
    @printf("  %-28s %-24s %10.3f ms  %6.1f%% of GEMM  err %.1e\n", routine, ladder, 1e3seconds, rate, err)
    println(io, join((op, ladder, n, routine, seconds, flops / seconds / 1e9, rate, err), ','))
    flush(io)
end

function run_size(io, n)
    GC.gc(); CUDA.reclaim()
    CUDA.seed!(1)
    cols = sort(randperm(MersenneTwister(1), n)[1:64])
    R = CUDA.rand(Float32, n, n)
    S = R .+ transpose(R)
    B = CUDA.rand(Float32, n, n)
    C = CUDA.zeros(Float32, n, n)
    err(X, Y; triangle = false) = relerr(C, X, Y, cols; triangle)

    @printf("\nn = %d\n", n)
    gemm = sample(() -> CUBLAS.gemm!('N', 'N', 1f0, S, B, 0f0, C))
    row(io, "gemm", "Float32", n, "cuBLAS GEMM", gemm, gemm, err(S, B))

    if "symm" in OPS
        t = sample(() -> NextLA.symm!('L', 'L', 1f0, S, B, 0f0, C))
        row(io, "symm", "Float32", n, "NextLA symm! dense", t, gemm, err(S, B))
        for ladder in LADDERS
            A = SymmMixedPrec(S, 'L'; precisions = precisions(ladder))
            fill!(C, NaN32)
            t = sample(() -> NextLA.symm!('L', 'L', 1f0, A, B, 0f0, C))
            row(io, "symm", ladder, n, "NextLA symm! SymmMixedPrec", t, gemm, err(S, B))
        end
    end
    if "gemm" in OPS
        for ladder in LADDERS
            M = FullMixedPrec(S; precisions = precisions(ladder))
            t = sample(() -> NextLA.recgemm!(1f0, S, B, 0f0, M))
            C .= reconstruct_matrix(M)
            row(io, "gemm", ladder, n, "NextLA recgemm! FullMixedPrec", t, gemm, err(S, B))
        end
    end
    if "syrk" in OPS
        for ladder in LADDERS
            M = SymmMixedPrec(S, 'L'; precisions = precisions(ladder))
            t = sample(() -> NextLA.recsyrk!(1f0, B, 0f0, M))
            C .= reconstruct_matrix(M)
            row(io, "syrk", ladder, n, "NextLA recsyrk! SymmMixedPrec", t, gemm,
                err(B, permutedims(B); triangle = true); triangle = true)
        end
    end
    if "dense" in OPS
        X, Y = Float16.(S), Float16.(B)      # below 2, so nothing overflows here
        foreach(CUDA.unsafe_free!, (R, S, B, C))
        for T in (Float32, Float16)
            scale = T == Float16 ? Float16(1 / 8) : Float16(1)      # keeps C under floatmax
            Xs, Ys = X .* scale, Y .* scale
            D = CUDA.zeros(T, n, n)
            derr(; triangle = false) = relerr(D, Xs, Ys, cols; triangle)
            types = "Float16*Float16->$T"
            ex = sample(() -> gemm_ex!(Xs, Ys, D))
            row(io, "dense", types, n, "cuBLAS GemmEx f32acc", ex, ex, derr())
            fill!(D, T(NaN))
            t = sample(() -> NextLA.symm!('L', 'L', 1, Xs, Ys, 0, D))
            row(io, "dense", types, n, "NextLA symm!", t, ex, derr())
            fill!(D, T(NaN))
            t = sample(() -> NextLA.gemmtr!('L', 'N', 'N', 1, Xs, Ys, 0, D))
            row(io, "dense", types, n, "NextLA gemmtr!", t, ex, derr(triangle = true); triangle = true)
        end
    end
    return nothing
end

function main()
    CUDA.functional() || error("no working CUDA GPU here; run this on a GPU node")
    println("GPU: ", CUDA.name(CUDA.device()), "   Julia ", VERSION, "   CUDA.jl ", pkgversion(CUDA),
            "   threads ", Threads.nthreads())
    mkpath(dirname(abspath(CSV)))
    failed = false
    open(CSV, "w") do io
        println(io, "op,types,n,routine,min_s,gflops,pct_of_gemm,rel_err")
        for n in SIZES
            try
                run_size(io, n)
            catch e      # keep the other sizes' rows, but fail the job
                failed = true
                println("FAILED n = $n: ", first(sprint(showerror, e, catch_backtrace()), 3000))
            end
        end
    end
    println("\nSaved ", CSV)
    failed && exit(1)
end

main()
