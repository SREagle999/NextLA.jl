# Speed of NextLA's KernelAbstractions GEMMTR on CUDA, against cuBLAS GEMM (full
# C) and cuBLAS SYRKX (the cuBLAS routine for one triangle of op(A) * op(B)ᵀ).
#
#   julia --project=bench bench/gemmtr_bench.jl       (on a GPU node)
#
# Settings, as environment variables:
#   BENCH_SIZES    n for the n×n C                (512,1024,2048,4096,8192)
#   BENCH_TYPES    element types                  (Float32)   e.g. Float16,Float32,Float64
#                  Float16: cuBLAS has no SYRKX, and CUDA.jl's FP16 gemm! is broken;
#                  the baseline is cuBLAS GEMM with Float32 accumulation (cublasGemmEx,
#                  row "cuBLAS GEMM f32acc"), what NextLA does, and the reference is
#                  GEMM in Float32 on the same values
#   BENCH_TRANS    transa transb pairs            (NT,TN,NN)
#                  NT and TN are what SYRKX computes (op(B) = Bᵀ of an n×k B, and
#                  Aᵀ * B of k×n A and B); NN has no cuBLAS triangle routine
#   BENCH_BCOLS    the inner dimension k: a number, or n for square   (n)
#   BENCH_SECONDS  sampling time per row          (1.0)
#   BENCH_NAIVE    1: also time GEMMTR_NAIVE!, as row "NextLA GEMMTR_NAIVE!"   (0)
#   BENCH_REGS     also time GEMMTR_KERNEL! with regs forced to each of these,
#                  as rows "NextLA regs=R"   (none)   e.g. 2,4,8
#   BENCH_CSV      output file                    (bench/results/gemmtr_<time>.csv)
#
# GFLOP/s count each routine's own work: n(n+1)k for the triangle (GEMMTR, SYRKX),
# 2n²k for GEMM. At equal GFLOP/s GEMMTR takes about half GEMM's time.
#
using NextLA, CUDA, LinearAlgebra, Printf
using Dates: now, format

_list(key, default) = String.(strip.(split(get(ENV, key, default), ',')))
const SIZES   = parse.(Int, _list("BENCH_SIZES", "512,1024,2048,4096,8192"))
const TYPES   = [getfield(Base, Symbol(t)) for t in _list("BENCH_TYPES", "Float32")]
const TRANS   = _list("BENCH_TRANS", "NT,TN,NN")
const BCOLS   = _list("BENCH_BCOLS", "n")
const SECONDS = parse(Float64, get(ENV, "BENCH_SECONDS", "1.0"))
const NAIVE   = get(ENV, "BENCH_NAIVE", "0") == "1"
const REGS    = isempty(get(ENV, "BENCH_REGS", "")) ? Int[] : parse.(Int, _list("BENCH_REGS", ""))
const CSV     = get(ENV, "BENCH_CSV") do
    joinpath(@__DIR__, "results", "gemmtr_$(format(now(), "yyyymmdd_HHMMSS")).csv")
end

# Seconds per call. One untimed call compiles; each sample waits for the GPU,
# since a launch returns before the work is done.
function sample(f)
    f(); CUDA.synchronize()
    times = Float64[]
    start = time_ns()
    while length(times) < 3 || (time_ns() - start < SECONDS * 1e9 && length(times) < 200)
        CUDA.synchronize()
        t = time_ns()
        f()
        CUDA.synchronize()
        push!(times, (time_ns() - t) / 1e9)
    end
    return sort!(times)
end

# Relative error over the lower triangle only (uplo = 'L' throughout): GEMMTR
# leaves the other one alone, GEMM writes it. In at least Float32.
function relerr_lower(X, Y)
    n = size(X, 1)
    W = promote_type(Float32, real(eltype(X)), real(eltype(Y)))
    D = ifelse.((1:n) .>= (1:n)', W.(X) .- W.(Y), zero(W))
    R = ifelse.((1:n) .>= (1:n)', W.(Y), zero(W))
    return Float64(norm(D) / norm(R))
end

has_cublas_syrkx(T, trans) = T in (Float32, Float64, ComplexF32, ComplexF64) && trans in ("NT", "TN")

# C = op(X) * op(Y) through cublasGemmEx, accumulating in Tc (as symm_bench.jl).
# Tc = Float32 is what NextLA does for Float16; Tc = Float16 is Hgemm.
function gemm_ex!(::Type{Tc}, ta, tb, X, Y, C) where {Tc}
    m, n = size(C)
    k = ta == 'N' ? size(X, 2) : size(X, 1)
    ct = Tc == Float32 ? CUDA.CUBLAS.CUBLAS_COMPUTE_32F : CUDA.CUBLAS.CUBLAS_COMPUTE_16F
    CUDA.CUBLAS.cublasGemmEx(CUDA.CUBLAS.handle(), ta, tb, m, n, k,
        CuRef{Tc}(one(Tc)), X, eltype(X), stride(X, 2), Y, eltype(Y), stride(Y, 2),
        CuRef{Tc}(zero(Tc)), C, eltype(C), stride(C, 2), ct, CUDA.CUBLAS.CUBLAS_GEMM_DEFAULT)
    return C
end

# Rough peak GPU bytes of one case: A, B, C, the reference, and the larger of the
# Float32 copies a Float16 reference needs and the error check's two n×n
# temporaries (in at least Float32).
function bytes_needed(::Type{T}, n, k) where {T}
    w = max(sizeof(T), 4)
    return sizeof(T) * (2n * k + n^2) + w * n^2 + max(T == Float16 ? 8n * k : 0, 2w * n^2)
end

function run_case(io, ::Type{T}, trans, n, k) where {T}
    ta, tb = trans[1], trans[2]
    GC.gc(); CUDA.reclaim()
    if bytes_needed(T, n, k) > 0.9 * CUDA.available_memory()
        @printf("\n%s  trans=%s  n=%d  k=%d: skipped, too big for GPU memory\n", T, trans, n, k)
        return nothing
    end
    CUDA.seed!(1)
    A = ta == 'N' ? CUDA.rand(T, n, k) : CUDA.rand(T, k, n)
    B = tb == 'N' ? CUDA.rand(T, k, n) : CUDA.rand(T, n, k)
    C = CUDA.zeros(T, n, n)
    uplo, α, β = 'L', one(T), zero(T)

    # Reference: cuBLAS GEMM of the full C; for Float16, in Float32 on the same values.
    if T == Float16
        A32, B32 = Float32.(A), Float32.(B)
        ref = CUDA.zeros(Float32, n, n)
        CUDA.CUBLAS.gemm!(ta, tb, 1f0, A32, B32, 0f0, ref)
        foreach(CUDA.unsafe_free!, (A32, B32))
    else
        ref = CUDA.zeros(T, n, n)
        CUDA.CUBLAS.gemm!(ta, tb, α, A, B, β, ref)
    end

    # The first case is the baseline of the "vs" column.
    nextla = ("NextLA gemmtr!", () -> NextLA.gemmtr!(uplo, ta, tb, α, A, B, β, C))
    cases = T == Float16 ?
        Any[("cuBLAS GEMM f32acc", () -> gemm_ex!(Float32, ta, tb, A, B, C)), nextla,
            ("cuBLAS GEMM", () -> gemm_ex!(Float16, ta, tb, A, B, C))] :
        Any[("cuBLAS GEMM", () -> CUDA.CUBLAS.gemm!(ta, tb, α, A, B, β, C)), nextla]
    has_cublas_syrkx(T, trans) &&
        push!(cases, ("cuBLAS SYRKX", () -> CUDA.CUBLAS.syrkx!(uplo, ta, α, A, B, β, C)))
    NAIVE && push!(cases, ("NextLA GEMMTR_NAIVE!", () -> NextLA.GEMMTR_NAIVE!(uplo, ta, tb, α, A, B, β, C)))
    for R in REGS
        push!(cases, ("NextLA regs=$R", () -> NextLA.GEMMTR_KERNEL!(uplo, ta, tb, α, A, B, β, C; regs = R)))
    end
    basename = cases[1][1]

    @printf("\n%s  trans=%s  n=%d  k=%d\n", T, trans, n, k)
    @printf("  %-22s %12s %12s %10s %12s %9s\n",
            "routine", "min ms", "median ms", "GFLOP/s", "vs baseline", "rel err")
    base = 0.0
    tol = sqrt(eps(real(T)))
    for (name, f) in cases
        flops = startswith(name, "cuBLAS GEMM") ? 2.0 * n^2 * k : 1.0 * n * (n + 1) * k
        fill!(C, T(NaN))     # beta = 0: whatever is in C must not show
        ts = sample(f)
        tmin, tmed = ts[1], ts[cld(end, 2)]
        name == basename && (base = tmin)
        err = relerr_lower(C, ref)
        err < tol || @warn "$name is WRONG, ignore its speed" err
        @printf("  %-22s %12.3f %12.3f %10.1f %11.2fx %9.1e\n", name,
                1e3tmin, 1e3tmed, flops / tmin / 1e9, tmin / base, err)
        println(io, join((T, trans, n, k, name, tmin, tmed, length(ts),
                          flops / tmin / 1e9, basename, tmin / base, err), ','))
        flush(io)
    end
    foreach(CUDA.unsafe_free!, (A, B, C, ref))
    return nothing
end

function main()
    CUDA.functional() || error("no working CUDA GPU here; run this on a GPU node")
    println("GPU: ", CUDA.name(CUDA.device()), "   Julia ", VERSION,
            "   CUDA.jl ", pkgversion(CUDA))
    println("vs baseline = time relative to cuBLAS GEMM of the full C (Float16: with Float32 accumulation), lower is better")
    mkpath(dirname(abspath(CSV)))
    open(CSV, "w") do io
        println(io, "type,trans,n,k,routine,min_s,median_s,samples,gflops,baseline,vs_baseline,rel_err")
        for T in TYPES, kspec in BCOLS, trans in TRANS, n in SIZES
            k = kspec == "n" ? n : parse(Int, kspec)
            run_case(io, T, trans, n, k)
        end
    end
    println("\nSaved ", CSV)
end

main()
