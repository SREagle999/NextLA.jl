export symm!, psymm!, SYMM_KERNEL!

# Symmetric matrix-matrix multiply (SYMM):
#
#   C := alpha*A*B + beta*C   (side = 'L', A is m×m)
#   C := alpha*B*A + beta*C   (side = 'R', A is n×n)
#
# where A is symmetric and only its `uplo` triangle is read. This is the BLAS
# xSYMM contract. The opposite triangle of A is never used, so it may hold
# anything, NaN included.
#
# How fast libraries do it, and what this file takes from them:
#
#  - Reference BLAS (dsymm.f) runs a triple loop. For each column of C it walks
#    the stored triangle once, adding each off-diagonal A[i,k] twice: once as
#    A[i,k] and once as its mirror A[k,i]. That is right, but it runs at
#    level-2 speed.
#  - GotoBLAS/OpenBLAS and BLIS reduce SYMM to GEMM. The only SYMM-specific
#    code is the packing routine: when a panel of A is copied into the
#    contiguous buffer the micro-kernel reads, the missing triangle is filled
#    in by mirroring. After that the GEMM micro-kernel runs unchanged. BLIS
#    names it outright: "symm is gemm with a symmetric pack".
#  - cuBLAS SYMM is typically well below GEMM throughput on the same shape.
#    That is why GPU codes (MAGMA, and the recursive-BLAS papers behind
#    this repo's rectrxm/recsyrk) cast SYMM into GEMMs on off-diagonal blocks.
#
# The Julia translation of that, and the shape of this file:
#
#  1. Recursive 2×2 split of A's dimension with _rec_split, the cut rule every
#     other recursive routine here uses. With A = [A11 A12; A21 A22] and the
#     stored off-diagonal block being A21 ('L') or A12 ('U'):
#
#       side 'L':  C1 = α(A11 B1 + A12 B2) + β C1
#                  C2 = α(A21 B1 + A22 B2) + β C2
#       side 'R':  C1 = α(B1 A11 + B2 A21) + β C1
#                  C2 = α(B1 A12 + B2 A22) + β C2
#
#     The two off-diagonal products are plain GEMMs. Their mirrored block is a
#     lazy `transpose` view and is never materialized, which is how GEMM
#     already reads it. Only the two diagonal blocks recurse. β is applied
#     exactly once to each block of C (on its first write); later
#     contributions accumulate with β = 1. Asymptotically every flop is in a
#     GEMM.
#  2. C1 and C2 are disjoint, so the two halves are independent and run as
#     separate tasks on the CPU (psymm!). This is the same task split
#     recsyrk! uses.
#  3. At a leaf (k <= threshold):
#     - CPU BLAS element types call BLAS.symm! directly.
#     - Vendor arrays reach the ext/ method (cuBLAS).
#     - Any other backend or element type does the BLIS-style symmetric pack:
#       one KernelAbstractions kernel mirrors the stored triangle into a
#       k×k workspace on the same device, then gemm! (mul!, so the vendor GEMM
#       on a GPU) does the product.
#     Because the leaf is at most threshold×threshold, the workspace is
#     bounded no matter how large A is. Packing the whole of A instead would
#     cost a second m×m matrix.
#
# Not done yet (see "Notes" in the docstrings):
#  - Float16 accumulates in Float16 on the generic path; recsyrk's
#    gemmEx!(…; compute_type=Float32) treatment would carry over.
#  - HEMM is this file with transpose → adjoint and a real diagonal.
#  - SYMM_KERNEL! fuses the pack into NextLA's own tiled matmul (it is
#    src/gemm/matmul.jl with a symmetric tile load), and psymm!(…; kernel=true)
#    runs on it plus GEMM_ADD! alone. It is portable, but on the CPU it is ~9x
#    slower than BLAS GEMM (n=512, 2 threads), so it is opt-in.
#  - Symmetry does not reduce SYMM's flops; it can halve its reads of A. Each
#    stored A[i,k] (i != k) feeds two outputs, C[i,:] += A[i,k]*B[k,:] and
#    C[k,:] += A[i,k]*B[i,:]: two independent FMA chains per load. That is the
#    inner loop of reference dsymm.f. A tiled kernel that does this writes to
#    C tiles it does not own, so it needs atomics or a schedule that pairs
#    workgroups; the kernel here reads each stored tile twice instead.

# Validates and returns (m, n, k): C and B are m×n, A is k×k with
# k = m ('L') or k = n ('R').
@inline function _symm_dims(side::Char, uplo::Char, A::AbstractMatrix,
                            B::AbstractMatrix, C::AbstractMatrix)
    (side == 'L' || side == 'R') || throw(ArgumentError("Unsupported side flag `$side`"))
    (uplo == 'U' || uplo == 'L') || throw(ArgumentError("Unsupported uplo flag `$uplo`"))
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("symm!: A must be square"))
    size(B) == size(C) ||
        throw(DimensionMismatch("symm!: B has size $(size(B)) but C has size $(size(C))"))
    m, n = size(C)
    k = side == 'L' ? m : n
    size(A, 1) == k ||
        throw(DimensionMismatch("symm!: A is $(size(A)) but side='$side' needs $k×$k for C of size $(size(C))"))
    return m, n, k
end

# C := beta*C, the whole operation when alpha == 0. As in BLAS, A and B are not
# read, and beta == 0 overwrites C, clearing NaN/Inf it held, rather than
# scaling it.
function _symm_scale!(beta, C::AbstractMatrix)
    if iszero(beta)
        fill!(C, zero(eltype(C)))
    elseif !isone(beta)
        C .*= beta
    end
    return C
end

# Whether CPU BLAS can take this call as is: one BlasFloat element type, all
# three strided with unit column stride, and on the host. A CuArray is a
# DenseArray and so a StridedMatrix too, hence the backend check.
@inline function _cpu_blas_symm(A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix)
    T = eltype(C)
    T <: Union{Float32,Float64,ComplexF32,ComplexF64} || return false
    (eltype(A) === T && eltype(B) === T) || return false
    (A isa StridedMatrix && B isa StridedMatrix && C isa StridedMatrix) || return false
    (stride(A, 1) == 1 && stride(B, 1) == 1 && stride(C, 1) == 1) || return false
    return KernelAbstractions.get_backend(C) isa KernelAbstractions.CPU
end

# W := A with the `uplo` triangle mirrored into the other: the symmetric pack.
# A KA kernel rather than a broadcast over transpose(A), because a Transpose of a
# SubArray of a device array is two wrappers deep and GPUArrays' broadcast does
# not see through that; it would fall back to scalar indexing.
@kernel function _symm_pack_kernel!(W, @Const(A), lower::Bool)
    i, j = @index(Global, NTuple)
    @inbounds W[i, j] = (lower ? i >= j : i <= j) ? A[i, j] : A[j, i]
end

function _symm_pack!(W::AbstractMatrix, uplo::Char, A::AbstractMatrix)
    backend = KernelAbstractions.get_backend(W)
    _symm_pack_kernel!(backend)(W, A, uplo == 'L'; ndrange = size(W))
    return W
end

# The generic leaf: symmetric pack into a k×k workspace, then one GEMM.
function _symm_packed!(side::Char, uplo::Char, alpha, A::AbstractMatrix,
                       B::AbstractMatrix, beta, C::AbstractMatrix)
    W = _symm_pack!(similar(A, size(A)), uplo, A)
    return side == 'L' ? gemm!(C, W, B, alpha, beta) : gemm!(C, B, W, alpha, beta)
end

# A[r, c] of the full symmetric matrix, read from the stored triangle only.
@inline _sym_at(A, r, c, lower::Bool) =
    (lower ? r >= c : r <= c) ? (@inbounds A[r, c]) : (@inbounds A[c, r])

# The tiled GEMM of src/gemm/matmul.jl with the symmetric pack fused into its
# tile load: a tile element outside the stored triangle is read from its mirror.
# There is no workspace and no separate pack launch.
#
#   left:  C (N×M) = alpha * Asym (N×N) * B (N×M) + beta * C,  R = N
#   right: C (N×M) = alpha * B (N×M) * Asym (M×M) + beta * C,  R = M
#
# It follows the same rules as matmul! and syrk_kernel!. N, R and M come in as
# arguments. I and J are recomputed in every block that @synchronize delimits,
# and no @synchronize sits under a condition. Tiles and the running sum are
# kept in TAcc, which is Float32 for an all-Float16 call.
@kernel function symm_kernel!(
    C, @Const(A), @Const(B), N::Int, R::Int, M::Int, ::Type{TAcc}, alpha, beta,
    left::Bool, lower::Bool, ::Val{BANK} = Val(1)
) where {TAcc, BANK}

    gi, gj = @index(Group, NTuple)
    i,  j  = @index(Local, NTuple)

    TS = @uniform @groupsize()[1]

    tile1 = @localmem TAcc (TS + BANK, TS)
    tile2 = @localmem TAcc (TS + BANK, TS)

    outval = @private TAcc 1
    @inbounds outval[1] = zero(TAcc)

    @uniform NUM_TILES = cld(R, TS)

    for t in 0:(NUM_TILES - 1)
        I = (gi - 1) * TS + i
        J = (gj - 1) * TS + j
        K = t * TS + j
        if I <= N && K <= R
            @inbounds tile1[i, j] = left ? _sym_at(A, I, K, lower) : B[I, K]
        else
            @inbounds tile1[i, j] = zero(TAcc)
        end

        K = t * TS + i
        if K <= R && J <= M
            @inbounds tile2[i, j] = left ? B[K, J] : _sym_at(A, K, J, lower)
        else
            @inbounds tile2[i, j] = zero(TAcc)
        end

        @synchronize

        I = (gi - 1) * TS + i
        J = (gj - 1) * TS + j
        if I <= N && J <= M
            tmp = zero(TAcc)
            @simd for k in 1:TS
                @inbounds tmp += tile1[i, k] * tile2[k, j]
            end
            outval[1] += tmp
        end

        @synchronize
    end

    I = (gi - 1) * TS + i
    J = (gj - 1) * TS + j
    if I <= N && J <= M
        acc = alpha * outval[1]
        # beta == 0 must not read C: it may hold NaN, as BLAS allows.
        @inbounds C[I, J] = iszero(beta) ? acc : acc + beta * C[I, J]
    end
end

"""
    SYMM_KERNEL!(side, uplo, alpha, A, B, beta, C) -> C

[`symm!`](@ref) computed by NextLA's own tiled KernelAbstractions matmul, with
no BLAS or vendor library underneath. Only the `uplo` triangle of `A` is read;
the mirror is taken during the tile load, so no symmetric copy of `A` is made.

Runs on any KernelAbstractions backend, for element types that fit in
workgroup-local memory (isbits; not `BigFloat`). An all-`Float16` call
accumulates in `Float32`. Like `GEMM_ADD!` it does not synchronize.
"""
function SYMM_KERNEL!(side::Char, uplo::Char, alpha, A::AbstractMatrix,
                      B::AbstractMatrix, beta, C::AbstractMatrix)
    m, n, k = _symm_dims(side, uplo, A, B, C)
    (m == 0 || n == 0) && return C
    iszero(alpha) && return _symm_scale!(beta, C)
    TAcc = _needs_wide_accum(A, B, C) ? Float32 : eltype(C)
    backend = KernelAbstractions.get_backend(C)
    symm_kernel!(backend, (TILE_DIM, TILE_DIM))(
        C, A, B, m, k, n, TAcc, TAcc(alpha), TAcc(beta), side == 'L', uplo == 'L';
        ndrange = (cld(m, TILE_DIM) * TILE_DIM, cld(n, TILE_DIM) * TILE_DIM))
    return C
end

# Off-diagonal GEMM on NextLA's tiled kernel. GEMM_ADD! only accumulates
# (C += alpha*X*Y), so a first write with beta != 1 scales C beforehand. That is
# one extra pass over that block of C, against the 2·k·m·n flops of the product.
function _gemm_kernel!(C, X, Y, alpha, beta)
    isone(beta) || _symm_scale!(beta, C)
    return GEMM_ADD!(X, Y, C, alpha)
end

const PSYMM_PARALLEL_THRESHOLD = 2048

"""
    _psymm_impl!(leaf, gemmf, side, uplo, alpha, A, B, beta, C, threshold, parallel)

Recursive driver behind [`symm!`](@ref) and [`psymm!`](@ref). Splits `A`'s
dimension 2×2, sends both off-diagonal products to
`gemmf(C, X, Y, alpha, beta)` (`gemm!`, or `_gemm_kernel!`), and recurses on the
diagonal blocks down to `leaf` at `size(A, 1) <= threshold`. With `parallel`,
the two independent halves of `C` run as separate tasks while the split is at
least `PSYMM_PARALLEL_THRESHOLD`.
"""
function _psymm_impl!(leaf::F, gemmf::G, side::Char, uplo::Char, alpha, A::AbstractMatrix,
                      B::AbstractMatrix, beta, C::AbstractMatrix,
                      threshold::Int, parallel::Bool) where {F, G}
    k = size(A, 1)
    if k <= threshold
        leaf(side, uplo, alpha, A, B, beta, C)
        return C
    end

    k1 = _rec_split(k)
    r1, r2 = 1:k1, (k1 + 1):k
    A11 = view(A, r1, r1)
    A22 = view(A, r2, r2)
    # The stored off-diagonal block, and the lazily mirrored one. Neither is copied.
    A21 = uplo == 'L' ? view(A, r2, r1) : transpose(view(A, r1, r2))
    A12 = uplo == 'L' ? transpose(view(A, r2, r1)) : view(A, r1, r2)

    spawn = parallel && k1 >= PSYMM_PARALLEL_THRESHOLD

    if side == 'L'
        B1, B2 = view(B, r1, :), view(B, r2, :)
        C1, C2 = view(C, r1, :), view(C, r2, :)
        top = () -> begin
            _psymm_impl!(leaf, gemmf, side, uplo, alpha, A11, B1, beta, C1, threshold, parallel)
            gemmf(C1, A12, B2, alpha, true)
        end
        bottom = () -> begin
            gemmf(C2, A21, B1, alpha, beta)
            _psymm_impl!(leaf, gemmf, side, uplo, alpha, A22, B2, true, C2, threshold, parallel)
        end
    else
        B1, B2 = view(B, :, r1), view(B, :, r2)
        C1, C2 = view(C, :, r1), view(C, :, r2)
        top = () -> begin
            _psymm_impl!(leaf, gemmf, side, uplo, alpha, A11, B1, beta, C1, threshold, parallel)
            gemmf(C1, B2, A21, alpha, true)
        end
        bottom = () -> begin
            gemmf(C2, B1, A12, alpha, beta)
            _psymm_impl!(leaf, gemmf, side, uplo, alpha, A22, B2, true, C2, threshold, parallel)
        end
    end

    if spawn
        @sync begin
            Threads.@spawn top()
            Threads.@spawn bottom()
        end
    else
        top()
        bottom()
    end
    return C
end

const SYMM_BLOCK_SIZE = 256

"""
    symm!(side, uplo, alpha, A, B, beta, C) -> C

Symmetric matrix-matrix multiply, in place:

- `side = 'L'`: `C := alpha * A * B + beta * C`, with `A` of size `m×m`
- `side = 'R'`: `C := alpha * B * A + beta * C`, with `A` of size `n×n`

where `B` and `C` are `m×n` and `A` is symmetric. `uplo` selects the triangle of
`A` that is read:
- `'U'`: upper triangle
- `'L'`: lower triangle

The other triangle of `A` is never used, so it may hold anything. `A` and `B` are
not written. As in BLAS, `alpha == 0` reads neither `A` nor `B`, and
`beta == 0` overwrites `C` without reading it. `C` must not alias `A` or `B`.

## Notes
- On the CPU with one `BlasFloat` element type and strided arrays, this is
  `LinearAlgebra.BLAS.symm!`.
- On CUDA it is `cuBLAS.symm!` (`ext/cuda/symm.jl`).
- Everywhere else (other backends, `Float16`, `BigFloat`, mixed element types,
  non-strided inputs) it runs the recursive GEMM-based algorithm of
  [`psymm!`](@ref) serially, with a symmetric pack plus GEMM at the leaves. It
  reaches the vendor GEMM through `mul!`.
- `Float16` currently accumulates in `Float16` on that generic path.
- This is SYMM, not HEMM: complex `A` is symmetric (`Aᵀ = A`), not Hermitian.
"""
function symm!(side::Char, uplo::Char, alpha, A::AbstractMatrix,
               B::AbstractMatrix, beta, C::AbstractMatrix)
    m, n, _ = _symm_dims(side, uplo, A, B, C)
    (m == 0 || n == 0) && return C
    iszero(alpha) && return _symm_scale!(beta, C)
    if _cpu_blas_symm(A, B, C)
        T = eltype(C)
        return BLAS.symm!(side, uplo, T(alpha), A, B, T(beta), C)
    end
    return _psymm_impl!(_symm_packed!, gemm!, side, uplo, alpha, A, B, beta, C,
                        SYMM_BLOCK_SIZE, false)
end

"""
    psymm!(side, uplo, alpha, A, B, beta, C, threshold=256; parallel=true, kernel=false) -> C

Recursive, task-parallel SYMM with the same contract as [`symm!`](@ref).

`A` is split 2×2 using the split rule shared by every recursive routine here
(`_rec_split`):
- The off-diagonal products go to `gemm!`, and the mirrored block is read
  through a lazy `transpose`, never copied.
- The two diagonal blocks recurse.
- Below `threshold`, each diagonal block goes to the backend SYMM: BLAS on the
  host, cuBLAS on CUDA, otherwise a symmetric pack plus GEMM.

All but `O(threshold · m · n)` of the flops run in GEMM. That matters wherever
the vendor SYMM is slower than its GEMM, which is the usual case on GPUs.

With `parallel = true` and a CPU backend, the two halves of `C` (which are
disjoint) run as separate tasks while the split point is at least
`PSYMM_PARALLEL_THRESHOLD`.

With `kernel = true`, no vendor library is used at all:
- The off-diagonal products run on NextLA's tiled KernelAbstractions matmul
  (`GEMM_ADD!`).
- The diagonal leaves run on [`SYMM_KERNEL!`](@ref), the same kernel with the
  symmetry read during the tile load.

This is the portable path: any KernelAbstractions backend, isbits element types
only. It is not the fast one where a tuned GEMM exists.

## Notes
- On the CPU, BLAS is itself multithreaded. Spawning on top of it can
  oversubscribe; set `BLAS.set_num_threads` or pass `parallel=false` when
  benchmarking.
"""
function psymm!(side::Char, uplo::Char, alpha, A::AbstractMatrix, B::AbstractMatrix,
                beta, C::AbstractMatrix, threshold::Int = SYMM_BLOCK_SIZE;
                parallel::Bool = true, kernel::Bool = false)
    threshold >= 1 || throw(ArgumentError("threshold must be positive, got $threshold"))
    m, n, _ = _symm_dims(side, uplo, A, B, C)
    (m == 0 || n == 0) && return C
    iszero(alpha) && return _symm_scale!(beta, C)
    cpu = KernelAbstractions.get_backend(C) isa KernelAbstractions.CPU
    par = parallel && cpu && Threads.nthreads() > 1
    kernel && return _psymm_impl!(SYMM_KERNEL!, _gemm_kernel!, side, uplo, alpha,
                                  A, B, beta, C, threshold, par)
    # Leaves go through symm!, so a vendor method in ext/ is picked up there.
    return _psymm_impl!(symm!, gemm!, side, uplo, alpha, A, B, beta, C, threshold, par)
end
