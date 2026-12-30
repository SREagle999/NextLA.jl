# Does NextLA's mixed-precision SYMM reach cuBLAS speed once it uses tensor cores?
#
#   julia --project=bench bench/symm_tensor.jl       (on a GPU node, or symm_tensor.sbatch)
#
# Everything is Float16 * Float16 accumulated in Float32, the product tensor cores do.
# Each NextLA row is the same symm! call, timed twice:
#   scalar   the kernel of src/tiled.jl as it is: Float32 muladds, no tensor cores
#   tensor   the same plan (block size, split-K), workgroups and tile loads, which mirror
#            A's stored triangle; only the multiply of two tiles is done by WMMA
# on a dense A, and on a SymmMixedPrec A, whose off-diagonal blocks go to cublasGemmEx in
# both rows: there only the leaves change. The baseline is cublasGemmEx on the full A,
# as cuBLAS has no Float16 SYMM.
#
# Settings, as environment variables:
#   BENCH_SIZES     n for the n×n A            (512,1024,2048,4096,8192)
#   BENCH_SIDES     L and/or R                 (L,R)
#   BENCH_BCOLS     B's other dimension: a number, or n for square B   (n)
#   BENCH_LADDERS   precisions of the SymmMixedPrec, off-diagonal blocks first
#                   (Float16/Float16,Float16/Float16/Float16). A leaf that is not Float16
#                   has no tensor-core product here and runs the scalar kernel.
#   BENCH_SECONDS   sampling time per row      (0.4)
#   BENCH_CSV       output file                (bench/results/symm_tensor_<time>.csv)
#
using NextLA, NextLA.MixedPrecision, CUDA, KernelAbstractions, LinearAlgebra, Printf
using CUDA: WMMA
using Dates: now, format
const CUBLAS = CUDA.CUBLAS

_list(key, default) = String.(strip.(split(get(ENV, key, default), ',')))
const SIZES   = parse.(Int, _list("BENCH_SIZES", "512,1024,2048,4096,8192"))
const SIDES   = first.(_list("BENCH_SIDES", "L,R"))
const BCOLS   = _list("BENCH_BCOLS", "n")
const LADDERS = _list("BENCH_LADDERS", "Float16/Float16,Float16/Float16/Float16")
const SECONDS = parse(Float64, get(ENV, "BENCH_SECONDS", "0.4"))
const CSV     = get(ENV, "BENCH_CSV") do
    joinpath(@__DIR__, "results", "symm_tensor_$(format(now(), "yyyymmdd_HHMMSS")).csv")
end

# ---------------------------------------------------------------------------
# The tensor-core kernel
# ---------------------------------------------------------------------------

# A fragment is a 16×16 matrix spread over the 32 threads of a warp. mma computes
# fragment += (16×16 of A) * (16×16 of B), so TILE_WG, the depth of a tile, fits.
const FRAG = 16
const MMA = WMMA.Config{FRAG, FRAG, FRAG, Float32}
const WARPS = NextLA.TILE_WG^2 ÷ 32
@assert NextLA.TILE_WG == FRAG

# The R×R fragments of a block are dealt to the 8 warps, P×Q adjacent ones each.
_frags_per_warp(::Val{4}) = (Val(1), Val(2))
_frags_per_warp(::Val{8}) = (Val(4), Val(2))

# Zero-based fragment row and column of the first fragment that a warp owns.
@inline _warp_origin(warp, ::Val{R}, ::Val{P}, ::Val{Q}) where {R, P, Q} =
    (warp % (R ÷ P) * P, warp ÷ (R ÷ P) * Q)

@inline _frag_zeros(::Val{P}, ::Val{Q}) where {P, Q} =
    ntuple(_ -> WMMA.fill_c(0f0, MMA), Val(P * Q))

# Rows 16f+1 : 16f+16 of a tile, all 16 columns.
@inline _frag_pointer(tile, f) = pointer(tile) + f * FRAG * sizeof(eltype(tile))

# acc + tile1 * transpose(tile2) on the warp's fragments, stored by columns as in tiled.jl.
# tile2 holds B's columns down its rows, which is B in row-major order.
@inline function _tensor_block(acc::NTuple{PQ, Any}, tile1, tile2, f0, g0, ::Val{P}, ::Val{Q}) where {PQ, P, Q}
    ld1, ld2 = size(tile1, 1) % Int32, size(tile2, 1) % Int32
    a = ntuple(p -> WMMA.load_a(_frag_pointer(tile1, f0 + p - 1), ld1, WMMA.ColMajor, MMA), Val(P))
    b = ntuple(q -> WMMA.load_b(_frag_pointer(tile2, g0 + q - 1), ld2, WMMA.RowMajor, MMA), Val(Q))
    return ntuple(x -> (@inbounds WMMA.mma(a[(x - 1) % P + 1], b[(x - 1) ÷ P + 1], acc[x], MMA)), Val(PQ))
end

# Writes the warp's fragments to C, scaled, or unscaled to slice gk of W under split-K.
# Which thread holds which element of a fragment is unspecified, so each one goes through
# the warp's own 16×16 of local memory; sync_warp orders that memory within the warp.
@inline function _tensor_store!(region, C, W, staging, acc::NTuple{PQ, Any}, warp, f0, g0, I0, J0,
                                i, j, m, n, gk, alpha, beta, ::Val{P}, ::Val{split}) where {PQ, P, split}
    frag = pointer(staging) + warp * FRAG^2 * sizeof(Float32)
    ntuple(Val(PQ)) do x
        WMMA.store_d(frag, (@inbounds acc[x]), Int32(FRAG), WMMA.ColMajor, MMA)
        CUDA.sync_warp()
        I = I0 + (f0 + (x - 1) % P) * FRAG + i
        for c in (j - 1) % 2 + 1:2:FRAG
            J = J0 + (g0 + (x - 1) ÷ P) * FRAG + c
            v = @inbounds staging[i, c, warp + 1]
            if split
                J <= n && (@inbounds W[I, J, gk] = v)
            elseif I <= m && J <= n && NextLA._in(region, I, J)
                @inbounds C[I, J] = iszero(beta) ? alpha * v : muladd(beta, C[I, J], alpha * v)
            end
        end
        CUDA.sync_warp()
        nothing
    end
    return nothing
end

# NextLA.tiled_kernel! with Float16 tiles, the sums in fragments and the multiply in WMMA.
@kernel cpu=false function tensor_kernel!(
    C, W, @Const(A), @Const(B), m::Int, n::Int, k::Int, tps::Int, alpha, beta,
    region, formA::Val, formB::Val, r::Val{R}, ::Val{split}
) where {R, split}

    gi, gj = @index(Group, NTuple)
    i, j = @index(Local, NTuple)

    # WMMA needs tile columns a multiple of 16 bytes apart; a pad of 16 rows, one of the
    # two of _tile_pad, gives that.
    tile1 = @localmem Float16 ((R + 1) * FRAG, FRAG)
    tile2 = @localmem Float16 ((R + 1) * FRAG, FRAG)
    staging = @localmem Float32 (FRAG, FRAG, WARPS)

    S = R * FRAG
    bi, bj, gk = NextLA._block(region, gi, gj, n, S, Val(split))
    I0, J0 = (bi - 1) * S, (bj - 1) * S
    p, q = _frags_per_warp(r)
    warp = (j - 1) ÷ 2                 # 32 threads: 16 values of i, two of j
    f0, g0 = _warp_origin(warp, r, p, q)

    acc = _frag_zeros(p, q)
    for tt in 0:(tps - 1)
        k0 = ((gk - 1) * tps + tt) * FRAG
        NextLA._tile_load!(tile1, A, formA, Val(false), I0, k0, i, j, m, k, r)
        NextLA._tile_load!(tile2, B, formB, Val(true), J0, k0, i, j, n, k, r)
        @synchronize
        acc = _tensor_block(acc, tile1, tile2, f0, g0, p, q)
        @synchronize
    end
    _tensor_store!(region, C, W, staging, acc, warp, f0, g0, I0, J0, i, j, m, n, gk,
                   alpha, beta, p, Val(split))
end

# Whether symm! uses tensor cores for Float16 operands summed in Float32.
const TENSOR_CORES = Ref(false)
const F16Matrix = CUDA.StridedCuMatrix{Float16}

# More specific than NextLA's own method, so every symm! on Float16 operands, a leaf of a
# SymmMixedPrec included, comes through here. For this script only: loading it changes
# NextLA for the whole session.
function NextLA._tiled_launch!(region, formA::Val, formB::Val, alpha, A::F16Matrix, B::F16Matrix,
                               beta, C::CUDA.StridedCuMatrix, m::Int, n::Int, k::Int,
                               ::Type{Float32}, r::Val{R}, P::Int) where {R}
    if !TENSOR_CORES[]
        stock = Tuple{Any, Val, Val, Any, Any, Any, Any, Any, Int, Int, Int, Type{Float32}, Val, Int}
        return invoke(NextLA._tiled_launch!, stock, region, formA, formB, alpha, A, B, beta, C,
                      m, n, k, Float32, r, P)
    end
    # A block of R = 2 is 4 fragments, too few for 8 warps.
    R == 2 && return NextLA._tiled_launch!(region, formA, formB, alpha, A, B, beta, C, m, n, k,
                                           Float32, Val(4), P)
    # From here as in NextLA._tiled_launch!, with the other kernel.
    S = R * FRAG
    backend = get_backend(C)
    tps = cld(cld(k, FRAG), P)
    P = cld(cld(k, FRAG), tps)
    split = P > 1
    W = split ? KernelAbstractions.allocate(backend, Float32, cld(m, S) * S, n, P) : nothing
    NextLA._tile_run!(tensor_kernel!(backend, (FRAG, FRAG)), NextLA._tile_maxregs(Float32, R),
        C, W, A, B, m, n, k, tps, Float32(alpha), Float32(beta), region, formA, formB, r, Val(split);
        ndrange = NextLA._groups(region, m, n, S, P) .* FRAG)
    split && NextLA.tiled_reduce!(backend, (32, 8))(C, W, P, Float32(alpha), Float32(beta), region;
                                                    ndrange = (m, n))
    return C
end

function with_tensor_cores(f, on::Bool)
    TENSOR_CORES[] = on
    try
        return f()
    finally
        TENSOR_CORES[] = false
    end
end

# ---------------------------------------------------------------------------
# Correctness, then speed
# ---------------------------------------------------------------------------

# C = X * Y through cublasGemmEx, accumulating in Float32.
function gemm_ex!(X, Y, C)
    m, n = size(C)
    CUBLAS.cublasGemmEx(CUBLAS.handle(), 'N', 'N', m, n, size(X, 2),
        CuRef{Float32}(1f0), X, eltype(X), stride(X, 2), Y, eltype(Y), stride(Y, 2),
        CuRef{Float32}(0f0), C, eltype(C), stride(C, 2),
        CUBLAS.CUBLAS_COMPUTE_32F, CUBLAS.CUBLAS_GEMM_DEFAULT)
    return C
end

relerr(X, Y) = Float64(norm(Float32.(X) .- Float32.(Y)) / norm(Float32.(Y)))
const TOL = 1e-3        # about eps(Float16): the operands are exact, only sums round

function symmetric_f16(n)
    R = CUDA.rand(Float32, n, n)
    return Float16.((R .+ transpose(R)) ./ 2)
end

# S with NaN outside the uplo triangle, so that a read of the wrong one shows.
function stored_triangle(S, uplo)
    r = 1:size(S, 1)
    # Each mask stays inside its broadcast: on its own it would be a CPU BitMatrix.
    return uplo == 'L' ? ifelse.(r .>= r', S, Float16(NaN)) : ifelse.(r .<= r', S, Float16(NaN))
end

# The tensor-core symm! against cuBLAS's Float32 GEMM: sizes that are no multiple of a
# block, both sides and triangles, every block size, with and without split-K.
function check_tensor_symm()
    failed = passed = 0
    for side in ('L', 'R'), uplo in ('L', 'U'), (m, n) in ((37, 150), (300, 129), (700, 33), (1000, 520)),
        regs in (4, 8), split in (1, 3), beta in (0f0, -0.5f0), TC in (Float32, Float16)

        S = symmetric_f16(side == 'L' ? m : n)
        B = CUDA.rand(Float16, m, n)
        C0 = CUDA.rand(TC, m, n)
        X, Y = side == 'L' ? (S, B) : (B, S)
        ref = Float32.(C0)
        CUBLAS.gemm!('N', 'N', 1.5f0, Float32.(X), Float32.(Y), beta, ref)
        C = iszero(beta) ? fill!(similar(C0), TC(NaN)) : copy(C0)
        with_tensor_cores(true) do
            NextLA.SYMM_KERNEL!(side, uplo, 1.5f0, stored_triangle(S, uplo), B, beta, C; regs, split)
        end
        err = relerr(C, ref)
        if err < TOL
            passed += 1
        else
            failed += 1
            println("  WRONG: ", (; side, uplo, m, n, regs, split, beta, TC, err))
        end
    end
    println("Tensor-core symm!: passed $passed, failed $failed")
    return failed == 0
end

# Fastest call in seconds. SymmMixedPrec's symm! launches from several tasks, each with its
# own stream, so this waits for the device.
function sample(f)
    f(); CUDA.device_synchronize()
    best, count, start = Inf, 0, time_ns()
    while count < 5 || (time_ns() - start < SECONDS * 1e9 && count < 300)
        t = time_ns()
        f()
        CUDA.device_synchronize()
        best = min(best, (time_ns() - t) / 1e9)
        count += 1
    end
    return best
end

function run_case(io, side, n, k)
    GC.gc(); CUDA.reclaim()
    CUDA.seed!(1)
    bdims = side == 'L' ? (n, k) : (k, n)
    S, B = symmetric_f16(n), CUDA.rand(Float16, bdims...)
    A = stored_triangle(S, 'L')
    C, ref = CUDA.zeros(Float32, bdims...), CUDA.zeros(Float32, bdims...)
    full(S, B) = side == 'L' ? (S, B) : (B, S)
    X32, Y32 = full(Float32.(S), Float32.(B))
    CUBLAS.gemm!('N', 'N', 1f0, X32, Y32, 0f0, ref)

    nextla(M) = () -> NextLA.symm!(side, 'L', 1f0, M, B, 0f0, C)
    cases = Any[("cuBLAS GemmEx FP16", "dense", true, () -> gemm_ex!(full(S, B)..., C)),
                ("cuBLAS GEMM FP32", "dense", false, () -> CUBLAS.gemm!('N', 'N', 1f0, X32, Y32, 0f0, C)),
                ("NextLA symm! scalar", "dense", false, nextla(A)),
                ("NextLA symm! tensor", "dense", true, nextla(A))]
    for ladder in LADDERS
        M = SymmMixedPrec(S, 'L'; precisions = DataType[getfield(Base, Symbol(t)) for t in split(ladder, '/')])
        push!(cases, ("NextLA symm! scalar", ladder, false, nextla(M)),
                     ("NextLA symm! tensor", ladder, true, nextla(M)))
    end

    R, P = NextLA._tiled_plan(CUDABackend(), NextLA.FullC(), Float32, bdims..., n)
    @printf("\nside=%s  n=%d  B=%d×%d  (dense plan: regs = %d, split = %d)\n", side, n, bdims..., R, P)
    @printf("  %-20s %-24s %10s %10s %14s %9s\n", "routine", "A", "min ms", "TFLOP/s", "% cuBLAS FP16", "rel err")
    flops, base, correct = 2.0 * n^2 * k, 0.0, true
    for (name, storage, tensor, f) in cases
        fill!(C, NaN32)      # beta = 0: whatever is in C must not show
        t = with_tensor_cores(() -> sample(f), tensor)
        iszero(base) && (base = t)
        err = relerr(C, ref)
        ok = err < TOL
        correct &= ok
        @printf("  %-20s %-24s %10.3f %10.1f %13.1f%% %9.1e%s\n", name, storage, 1e3t,
                flops / t / 1e12, 100base / t, err, ok ? "" : "  WRONG, ignore its speed")
        println(io, join((side, n, k, name, storage, t, flops / t / 1e9, 100base / t, err), ','))
        flush(io)
    end
    return correct
end

function main()
    CUDA.functional() || error("no working CUDA GPU here; run this on a GPU node")
    println("GPU: ", CUDA.name(CUDA.device()), "   Julia ", VERSION, "   CUDA.jl ", pkgversion(CUDA),
            "   threads ", Threads.nthreads())
    check_tensor_symm() || exit(1)
    mkpath(dirname(abspath(CSV)))
    correct = true
    open(CSV, "w") do io
        println(io, "side,n,k,routine,storage,min_s,gflops,pct_of_cublas_fp16,rel_err")
        for kspec in BCOLS, side in SIDES, n in SIZES
            correct &= run_case(io, side, n, kspec == "n" ? n : parse(Int, kspec))
        end
    end
    println("\nSaved ", CSV)
    correct || exit(1)
end

main()
