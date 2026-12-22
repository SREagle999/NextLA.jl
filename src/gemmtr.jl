export gemmtr!, GEMMTR_KERNEL!, GEMMTR_NAIVE!

# General matrix-matrix multiply that updates one triangle of C (BLAS ?gemmtr,
# formerly ?gemmt):
#   C := alpha * op(A) * op(B) + beta * C,  only the `uplo` triangle of C
# with C n×n, op(A) n×k, op(B) k×n, and op(X) = X, transpose(X) or adjoint(X)
# for trans = 'N', 'T' or 'C'. The other triangle of C is neither read nor
# written. KernelAbstractions only: no BLAS or vendor library is called.

# Validates and returns (n, k).
@inline function _gemmtr_dims(uplo::Char, transa::Char, transb::Char,
                              A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix)
    (uplo == 'U' || uplo == 'L') || throw(ArgumentError("Unsupported uplo flag `$uplo`"))
    transa in ('N', 'T', 'C') || throw(ArgumentError("Unsupported transa flag `$transa`"))
    transb in ('N', 'T', 'C') || throw(ArgumentError("Unsupported transb flag `$transb`"))
    size(C, 1) == size(C, 2) ||
        throw(DimensionMismatch("gemmtr!: C must be square, got $(size(C))"))
    n = size(C, 1)
    na, ka = transa == 'N' ? size(A) : reverse(size(A))
    kb, nb = transb == 'N' ? size(B) : reverse(size(B))
    na == n || throw(DimensionMismatch("gemmtr!: op(A) is $na×$ka but C is $n×$n"))
    nb == n || throw(DimensionMismatch("gemmtr!: op(B) is $kb×$nb but C is $n×$n"))
    ka == kb || throw(DimensionMismatch("gemmtr!: op(A) is $na×$ka but op(B) is $kb×$nb"))
    # Required by @localmem.
    isbitstype(eltype(C)) ||
        throw(ArgumentError("gemmtr!: element type $(eltype(C)) is not isbits"))
    return n, ka
end

# op(X)[r, c]. trans is a Val so that each case compiles its own load.
@inline _gemmtr_op(X, r, c, ::Val{'N'}) = @inbounds X[r, c]
@inline _gemmtr_op(X, r, c, ::Val{'T'}) = @inbounds X[c, r]
@inline _gemmtr_op(X, r, c, ::Val{'C'}) = @inbounds conj(X[c, r])

@inline _gemmtr_in(I, J, lower::Bool) = lower ? I >= J : I <= J

# C := beta*C on the triangle only. beta == 0 overwrites, clearing any NaN.
@kernel function gemmtr_scale_kernel!(C, beta, ::Val{lower}) where {lower}
    I, J = @index(Global, NTuple)
    if _gemmtr_in(I, J, lower)
        @inbounds C[I, J] = iszero(beta) ? zero(eltype(C)) : beta * C[I, J]
    end
end

function _gemmtr_scale!(uplo::Char, beta, C::AbstractMatrix)
    isone(beta) && return C
    n = size(C, 1)
    backend = KernelAbstractions.get_backend(C)
    gemmtr_scale_kernel!(backend, (16, 16))(C, eltype(C)(beta), Val(uplo == 'L'); ndrange = (n, n))
    return C
end

# One work-item per element of C, the full n×n grid launched; work-items outside
# the triangle return at once. Each reads a row of op(A) and a column of op(B)
# straight from global memory.
@kernel function gemmtr_naive_kernel!(C, @Const(A), @Const(B), K::Int, ::Type{TAcc},
                                      alpha, beta, ::Val{lower}, ta::Val, tb::Val) where {TAcc, lower}
    I, J = @index(Global, NTuple)
    if _gemmtr_in(I, J, lower)
        s = zero(TAcc)
        for l in 1:K
            s = muladd(TAcc(_gemmtr_op(A, I, l, ta)), TAcc(_gemmtr_op(B, l, J, tb)), s)
        end
        v = alpha * s
        # beta == 0 must not read C.
        @inbounds C[I, J] = iszero(beta) ? v : muladd(beta, TAcc(C[I, J]), v)
    end
end

"""
    GEMMTR_NAIVE!(uplo, transa, transb, alpha, A, B, beta, C) -> C

The naive parallel GEMMTR: one work-item per element of `C`, no tiling. Kept as
the baseline that [`GEMMTR_KERNEL!`](@ref), behind [`gemmtr!`](@ref), is
measured against. An
all-`Float16` call accumulates in `Float32`. Does not synchronize.
"""
function GEMMTR_NAIVE!(uplo::Char, transa::Char, transb::Char, alpha, A::AbstractMatrix,
                       B::AbstractMatrix, beta, C::AbstractMatrix)
    n, k = _gemmtr_dims(uplo, transa, transb, A, B, C)
    n == 0 && return C
    (iszero(alpha) || k == 0) && return _gemmtr_scale!(uplo, beta, C)
    TAcc = _needs_wide_accum(A, B, C) ? Float32 : eltype(C)
    backend = KernelAbstractions.get_backend(C)
    gemmtr_naive_kernel!(backend, (16, 16))(C, A, B, k, TAcc, TAcc(alpha), TAcc(beta),
        Val(uplo == 'L'), Val(transa), Val(transb); ndrange = (n, n))
    return C
end

# ---------------------------------------------------------------------------
# The tiled kernel. It is symm_kernel! (src/symm.jl) with three changes: the grid
# has only the blocks of C on or inside the triangle, the tile loads read op(A)
# and op(B) for any trans, and stores keep to the triangle. The register blocks,
# their layout and the CUDA methods behind them (_symm_ld4, _symm_st4!,
# _symm_run!) are SYMM's, shared.

# Block (bi, bj), 1-based, of the g-th block of the lower triangle of blocks, in
# rows: (1,1), (2,1), (2,2), (3,1), ... The upper triangle is its transpose.
# Float32 sqrt, then a step either way to undo its rounding.
@inline function _gemmtr_bij(g, ::Val{lower}) where {lower}
    t = g - 1
    r = unsafe_trunc(Int, (sqrt(Float32(8t + 1)) - 1f0) / 2f0)
    r = (r + 1) * (r + 2) ÷ 2 <= t ? r + 1 : r
    r = r * (r + 1) ÷ 2 > t ? r - 1 : r
    c = t - r * (r + 1) ÷ 2
    return lower ? (r + 1, c + 1) : (c + 1, r + 1)
end

@inline _gemmtr_cj(x, ::Val{t}) where {t} = t == 'C' ? conj(x) : x

# Rows of padding of a tile. Stored with i down its rows (op = 'N' for tile1, a
# transposed B for tile2), a warp's two j store a tile column apart: S + 16 puts
# them 16 banks apart, as in SYMM. Stored with i across its columns, S + 4 makes
# the 16 i fall in 8 banks, not one (the column length at S + 16 is 0 mod 16).
# Both keep the columns 16 bytes long for _symm_ld4.
@inline _gemmtr_pad(down::Bool) = down ? SYMM_WG : 4

@inline function _gemmtr_store!(C, acc::NTuple{RR}, I0, J0, i, j, N, alpha, beta,
                                ::Val{lower}, r::Val{R}) where {RR, R, lower}
    ntuple(Val(RR)) do q
        I = I0 - i + 1 + _symm_own(i, (q - 1) % R + 1, r)
        J = J0 - j + 1 + _symm_own(j, (q - 1) ÷ R + 1, r)
        if I <= N && J <= N && _gemmtr_in(I, J, lower)
            v = @inbounds alpha * acc[q]
            # beta == 0 must not read C.
            @inbounds C[I, J] = iszero(beta) ? v : muladd(beta, C[I, J], v)
        end
        nothing
    end
    return nothing
end

"""Tiled C (N×N) = alpha * op(A) * op(B) + beta * C on one triangle, K the inner
dimension. A workgroup computes an S×S block of C, S = R*SYMM_WG, and each
work-item an R×R share of it in registers, laid out as in symm_kernel!. The first
group index runs over the blocks on or inside the triangle only (_gemmtr_bij),
nb(nb+1)/2 of the nb² of C; diagonal blocks are computed whole and stored
masked. The second runs over the slices of K with split (split-K): each slice's
unscaled partial sum goes to W[:, :, slice], and gemmtr_reduce! adds them.

Tile loads: work-item (i, j) reads op(A)'s rows (op(B)'s columns) of the block
at i + SYMM_WG*r when the operand is stored that way round (op = 'N' for A, 'T'
or 'C' for B), and at j + SYMM_WG*r with k at i otherwise, so that i, the
fastest work-item index, walks down a column of A or B in memory either way.

Indices are recomputed after each @synchronize because plain locals do not
survive one on the CPU backend."""
@kernel function gemmtr_kernel!(
    C, W, @Const(A), @Const(B), N::Int, K::Int, tps::Int, ::Type{TAcc}, alpha, beta,
    ::Val{lower}, ::Val{ta}, ::Val{tb}, ::Val{R}, ::Val{split}
) where {TAcc, lower, ta, tb, R, split}

    gi, gk = @index(Group, NTuple)
    i,  j  = @index(Local, NTuple)

    tile1 = @localmem TAcc (R * SYMM_WG + _gemmtr_pad(ta == 'N'), SYMM_WG)
    tile2 = @localmem TAcc (R * SYMM_WG + _gemmtr_pad(tb != 'N'), SYMM_WG)

    acc = @private NTuple{R * R, TAcc} 1
    @inbounds acc[1] = _symm_zeros(TAcc, Val(R * R))

    # Every workgroup runs tps iterations (a loop holding a @synchronize must not
    # depend on the group on the CPU backend); tiles past K load as zeros.
    for tt in 0:(tps - 1)
        bi, bj = _gemmtr_bij(gi, Val(lower))
        Ib = (bi - 1) * R * SYMM_WG
        Jb = (bj - 1) * R * SYMM_WG
        kb = ((split ? gk : 1) - 1) * tps * SYMM_WG + tt * SYMM_WG

        for r in 0:(R - 1)
            if ta == 'N'            # A[I, k]
                I = Ib + i + r * SYMM_WG
                k = kb + j
                @inbounds tile1[i + r * SYMM_WG, j] = (I <= N && k <= K) ?
                    TAcc(A[I, k]) : zero(TAcc)
            else                    # A[k, I]
                I = Ib + j + r * SYMM_WG
                k = kb + i
                @inbounds tile1[j + r * SYMM_WG, i] = (I <= N && k <= K) ?
                    TAcc(_gemmtr_cj(A[k, I], Val(ta))) : zero(TAcc)
            end
        end
        for r in 0:(R - 1)
            if tb == 'N'            # B[k, J]
                J = Jb + j + r * SYMM_WG
                k = kb + i
                @inbounds tile2[j + r * SYMM_WG, i] = (J <= N && k <= K) ?
                    TAcc(B[k, J]) : zero(TAcc)
            else                    # B[J, k]
                J = Jb + i + r * SYMM_WG
                k = kb + j
                @inbounds tile2[i + r * SYMM_WG, j] = (J <= N && k <= K) ?
                    TAcc(_gemmtr_cj(B[J, k], Val(tb))) : zero(TAcc)
            end
        end

        @synchronize

        @inbounds acc[1] = _symm_block(acc[1], tile1, tile2, i, j, Val(R))

        @synchronize
    end

    bi, bj = _gemmtr_bij(gi, Val(lower))
    I0 = (bi - 1) * R * SYMM_WG + i
    J0 = (bj - 1) * R * SYMM_WG + j
    if split
        # @inline at the call: without it the store stays a call, and the R²
        # accumulators go to it through local memory.
        @inbounds @inline _symm_store_partial!(W, acc[1], I0, J0, i, j, N, N, gk, Val(R))
    else
        @inbounds @inline _gemmtr_store!(C, acc[1], I0, J0, i, j, N, alpha, beta, Val(lower), Val(R))
    end
end

# C := alpha * sum(W, dims = 3) + beta * C on the triangle, for split-K. beta == 0
# does not read C.
@kernel function gemmtr_reduce!(C, @Const(W), P::Int, alpha, beta, ::Val{lower}) where {lower}
    I, J = @index(Global, NTuple)
    if _gemmtr_in(I, J, lower)
        s = @inbounds W[I, J, 1]
        for p in 2:P
            s += @inbounds W[I, J, p]
        end
        v = alpha * s
        @inbounds C[I, J] = iszero(beta) ? v : muladd(beta, C[I, J], v)
    end
end

# Workgroups of blocks of side R*SYMM_WG on or inside the triangle.
_gemmtr_groups(n::Int, R::Int) = (nb = cld(n, R * SYMM_WG); nb * (nb + 1) ÷ 2)

# K-tiles a slice of split-K has at the least. SYMM's 8 is too few here: with
# half SYMM's workgroups, its plan split K at n = 1024-2048 where that only
# added the workspace's traffic (quick run 03: x0.79). From the sweep of every
# (regs, split) (run 06, L40S FP32): at k = 256 no split is best; at 1024² (4, 2),
# at 2048² (8, 2), at n = 512, k = 4096 (8, 16) or (4, 8). 32 tiles (k = 512 a
# slice) picks within 11% of the best swept in each case.
const GEMMTR_MIN_SLICE_TILES = 32

# Slices of K: enough for SYMM_MIN_GROUPS workgroups, each of at least
# GEMMTR_MIN_SLICE_TILES K-tiles. 1 means no split.
function _gemmtr_split(n::Int, k::Int, R::Int)
    g = _gemmtr_groups(n, R)
    g >= SYMM_MIN_GROUPS && return 1
    return max(1, min(cld(SYMM_MIN_GROUPS, g), cld(k, SYMM_WG) ÷ GEMMTR_MIN_SLICE_TILES))
end

# (R, slices), as _symm_plan with the triangle's workgroups: the largest R that,
# with K split as far as _gemmtr_split allows, makes SYMM_MIN_SPLIT_GROUPS
# workgroups. On an L40S, FP32, at k = 256: R = 2 at n = 512, 4 at 1024, 8 from
# 2048, none split. The CPU backend does not split.
function _gemmtr_plan(backend, ::Type{T}, n::Int, k::Int) where {T}
    backend isa KernelAbstractions.CPU &&
        return (_gemmtr_groups(n, 4) >= SYMM_MIN_GROUPS ? 4 : 2, 1)
    rmax = sizeof(T) <= 4 ? 8 : 4
    for R in (8, 4)
        R <= rmax || continue
        P = _gemmtr_split(n, k, R)
        _gemmtr_groups(n, R) * P >= SYMM_MIN_SPLIT_GROUPS && return (R, P)
    end
    return (2, _gemmtr_split(n, k, 2))
end

function _gemmtr_launch!(uplo::Char, ta::Char, tb::Char, alpha, A, B, beta, C, n::Int, k::Int,
                         ::Type{TAcc}, r::Val{R}, P::Int) where {TAcc, R}
    S = R * SYMM_WG
    backend = KernelAbstractions.get_backend(C)
    # Slices of tps whole tiles, recounted so that none is empty.
    tps = cld(cld(k, SYMM_WG), P)
    P = cld(cld(k, SYMM_WG), tps)
    split = P > 1
    # Rows padded to whole blocks, for _symm_store_partial!'s 4-row stores.
    W = split ? KernelAbstractions.allocate(backend, TAcc, cld(n, S) * S, n, P) : nothing
    lower = Val(uplo == 'L')
    # uplo and the trans flags are Vals so that each case compiles its own
    # kernel. _symm_run! is SYMM's launch: on CUDA with always_inline, and at
    # R = 8 FP32 with at most 128 registers (ext/cuda/symm_kernel.jl).
    _symm_run!(gemmtr_kernel!(backend, (SYMM_WG, SYMM_WG)), _symm_maxregs(TAcc, R),
        C, W, A, B, n, k, tps, TAcc, TAcc(alpha), TAcc(beta), lower, Val(ta), Val(tb), r, Val(split);
        ndrange = (_gemmtr_groups(n, R) * SYMM_WG, P * SYMM_WG))
    split && gemmtr_reduce!(backend, (32, 8))(C, W, P, TAcc(alpha), TAcc(beta), lower; ndrange = (n, n))
    return C
end

"""
    GEMMTR_KERNEL!(uplo, transa, transb, alpha, A, B, beta, C; regs=nothing, split=nothing) -> C

The tiled kernel behind [`gemmtr!`](@ref). Element types must be isbits. An
all-`Float16` call accumulates in `Float32`. Does not synchronize.

`regs` (2, 4 or 8) is the side of the block of `C` each work-item keeps in
registers; 8 needs elements of at most 8 bytes. `split` is the number of slices
the inner dimension is cut into (split-K), through a workspace of about
`n×n×split` elements and a second kernel. By default both follow from the sizes
and the element type, as for [`SYMM_KERNEL!`](@ref), counting only the blocks of
`C` on or inside the triangle.
"""
function GEMMTR_KERNEL!(uplo::Char, transa::Char, transb::Char, alpha, A::AbstractMatrix,
                        B::AbstractMatrix, beta, C::AbstractMatrix;
                        regs::Union{Nothing, Int} = nothing,
                        split::Union{Nothing, Int} = nothing)
    n, k = _gemmtr_dims(uplo, transa, transb, A, B, C)
    n == 0 && return C
    (iszero(alpha) || k == 0) && return _gemmtr_scale!(uplo, beta, C)
    TAcc = _needs_wide_accum(A, B, C) ? Float32 : eltype(C)
    backend = KernelAbstractions.get_backend(C)
    R, P = regs === nothing ? _gemmtr_plan(backend, TAcc, n, k) :
           (regs, backend isa KernelAbstractions.CPU ? 1 : _gemmtr_split(n, k, regs))
    split === nothing || (P = split)
    P >= 1 || throw(ArgumentError("split must be at least 1, got $P"))
    # The tiles would take over 64 KiB of local memory, more than GPUs allow.
    R == 8 && sizeof(TAcc) > 8 &&
        throw(ArgumentError("regs = 8 needs elements of at most 8 bytes, got $TAcc"))
    R == 2 && return _gemmtr_launch!(uplo, transa, transb, alpha, A, B, beta, C, n, k, TAcc, Val(2), P)
    R == 4 && return _gemmtr_launch!(uplo, transa, transb, alpha, A, B, beta, C, n, k, TAcc, Val(4), P)
    R == 8 && return _gemmtr_launch!(uplo, transa, transb, alpha, A, B, beta, C, n, k, TAcc, Val(8), P)
    throw(ArgumentError("regs must be 2, 4 or 8, got $R"))
end

"""
    gemmtr!(uplo, transa, transb, alpha, A, B, beta, C) -> C

General matrix-matrix multiply into one triangle of `C`, in place:

    C := alpha * op(A) * op(B) + beta * C

with `C` of size `n×n`, `op(A)` `n×k` and `op(B)` `k×n`. `op(X)` is `X`,
`transpose(X)` or `adjoint(X)` for `trans = 'N'`, `'T'` or `'C'`. Only the `uplo`
triangle of `C` (`'U'` or `'L'`, diagonal included) is read and written; the
other is left as it was. `alpha == 0` reads neither `A` nor `B`; `beta == 0`
overwrites the triangle without reading it. `C` must not alias `A` or `B`.

Element types must be isbits. Does not synchronize.
"""
function gemmtr!(uplo::Char, transa::Char, transb::Char, alpha, A::AbstractMatrix,
                 B::AbstractMatrix, beta, C::AbstractMatrix)
    return GEMMTR_KERNEL!(uplo, transa, transb, alpha, A, B, beta, C)
end
