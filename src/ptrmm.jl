export ptrmm!, TRMM_KERNEL!

# Triangular matrix-matrix multiply, reading only the `uplo` triangle of A.
# KernelAbstractions only: no BLAS or vendor library is called (trmm! in
# trsm/trmm.jl is the one that routes to those).
#
# It is symm!'s tiled kernel, with A's other triangle loaded as zeros, and with
# each workgroup skipping the tiles of A that are zero throughout: half the work.

# Validates and returns (m, n): B and C are m×n.
@inline function _ptrmm_dims(side::Char, uplo::Char, transa::Char, diag::Char,
                             A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix)
    (side == 'L' || side == 'R') || throw(ArgumentError("Unsupported side flag `$side`"))
    (uplo == 'U' || uplo == 'L') || throw(ArgumentError("Unsupported uplo flag `$uplo`"))
    (transa == 'N' || transa == 'T' || transa == 'C') ||
        throw(ArgumentError("Unsupported transa flag `$transa`"))
    (diag == 'N' || diag == 'U') || throw(ArgumentError("Unsupported diag flag `$diag`"))
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("ptrmm!: A must be square"))
    size(B) == size(C) ||
        throw(DimensionMismatch("ptrmm!: B has size $(size(B)) but the other m×n array has size $(size(C))"))
    m, n = size(C)
    k = side == 'L' ? m : n
    size(A, 1) == k ||
        throw(DimensionMismatch("ptrmm!: A is $(size(A)) but side='$side' needs $k×$k for B of size $(size(B))"))
    # Required by @localmem.
    isbitstype(eltype(C)) ||
        throw(ArgumentError("ptrmm!: element type $(eltype(C)) is not isbits"))
    return m, n
end

# op(A)[r, c], with the zeros and the unit diagonal filled in. `lower` is the
# triangle of op(A), not of A. The load is unconditional and its value selected,
# so work-items do not branch apart.
@inline function _tri_at(A, r, c, lower::Bool, trans::Char, unit::Bool)
    x = @inbounds trans == 'N' ? A[r, c] : A[c, r]
    trans == 'C' && (x = conj(x))
    unit && (x = ifelse(r == c, one(x), x))
    return ifelse(lower ? r >= c : r <= c, x, zero(x))
end

# The workgroup's index, for bounding a loop that holds a @synchronize. On the CPU
# backend such a loop encloses the work-items, where @index(Group) is undefined.
@inline function _group_ntuple(ctx)
    g = ctx.groupindex                # nothing on a GPU
    return g === nothing ? KernelAbstractions.__index_Group_NTuple(ctx) : Tuple(g)
end

# With T = op(A):
#   left:  C (N×M) = alpha * T (N×N) * B,  K = N
#   right: C (N×M) = alpha * B * T (M×M),  K = M
#
# Tiles, registers and indexing are those of symm_kernel!, whose comments explain
# them. What differs is the range of t. For block g of T's free index, the columns
# (left) or rows (right) up to g's last row are nonzero when `head`, and those from
# g's first on when not.
@kernel function trmm_kernel!(
    C, @Const(A), @Const(B), N::Int, K::Int, M::Int, ::Type{TAcc}, alpha,
    ::Val{left}, ::Val{lower}, ::Val{trans}, ::Val{unit}, ::Val{R}
) where {TAcc, left, lower, trans, unit, R}

    gi, gj = @index(Group, NTuple)
    i,  j  = @index(Local, NTuple)

    @uniform g      = _group_ntuple(__ctx__)[left ? 1 : 2]
    @uniform head   = left == lower
    @uniform tfirst = head ? 0 : (g - 1) * R
    @uniform tlast  = (head ? min(g * R, cld(K, SYMM_WG)) : cld(K, SYMM_WG)) - 1

    tile1 = @localmem TAcc (R * SYMM_WG, SYMM_WG)
    tile2 = @localmem TAcc (R * SYMM_WG, SYMM_WG)

    acc = @private NTuple{R * R, TAcc} 1
    @inbounds acc[1] = _symm_zeros(TAcc, Val(R * R))

    for t in tfirst:tlast
        I0 = (gi - 1) * R * SYMM_WG + i
        J0 = (gj - 1) * R * SYMM_WG + j

        k1 = t * SYMM_WG + j
        for r in 0:(R - 1)
            I = I0 + r * SYMM_WG
            @inbounds tile1[i + r * SYMM_WG, j] = (I <= N && k1 <= K) ?
                TAcc(left ? _tri_at(A, I, k1, lower, trans, unit) : B[I, k1]) : zero(TAcc)
        end

        k2 = t * SYMM_WG + i
        for r in 0:(R - 1)
            J = J0 + r * SYMM_WG
            @inbounds tile2[j + r * SYMM_WG, i] = (J <= M && k2 <= K) ?
                TAcc(left ? B[k2, J] : _tri_at(A, k2, J, lower, trans, unit)) : zero(TAcc)
        end

        @synchronize

        @inbounds acc[1] = _symm_block(acc[1], tile1, tile2, i, j, Val(R))

        @synchronize
    end

    I0 = (gi - 1) * R * SYMM_WG + i
    J0 = (gj - 1) * R * SYMM_WG + j
    @inbounds _symm_store!(C, acc[1], I0, J0, N, M, alpha, zero(TAcc), Val(R))
end

function _trmm_launch!(side::Char, uplo::Char, transa::Char, diag::Char, alpha, A, B, C,
                       m::Int, n::Int, ::Type{TAcc}, r::Val{R}) where {TAcc, R}
    S = R * SYMM_WG
    lower = (uplo == 'L') == (transa == 'N')          # of op(A)
    # Real 'C' is 'T': do not compile it twice.
    trans = transa == 'C' && eltype(A) <: Real ? 'T' : transa
    trmm_kernel!(KernelAbstractions.get_backend(C), (SYMM_WG, SYMM_WG))(
        C, A, B, m, size(A, 1), n, TAcc, TAcc(alpha),
        Val(side == 'L'), Val(lower), Val(trans), Val(diag == 'U'), r;
        ndrange = (cld(m, S) * SYMM_WG, cld(n, S) * SYMM_WG))
    return C
end

"""
    TRMM_KERNEL!(side, uplo, transa, diag, alpha, A, B, C; regs=nothing) -> C

The kernel launch behind [`ptrmm!`](@ref), into a `C` that must not alias `A` or
`B`. Element types must be isbits. An all-`Float16` call accumulates in `Float32`.
Does not synchronize.

`regs` (2, 4 or 8) is as for [`SYMM_KERNEL!`](@ref).
"""
function TRMM_KERNEL!(side::Char, uplo::Char, transa::Char, diag::Char, alpha,
                      A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix;
                      regs::Union{Nothing, Int} = nothing)
    m, n = _ptrmm_dims(side, uplo, transa, diag, A, B, C)
    (m == 0 || n == 0) && return C
    iszero(alpha) && return fill!(C, zero(eltype(C)))
    TAcc = _needs_wide_accum(A, B, C) ? Float32 : eltype(C)
    R = regs === nothing ?
        _symm_regs(KernelAbstractions.get_backend(C), TAcc, m, n) : regs
    # The tiles would take 64 KiB of local memory, more than GPUs allow.
    R == 8 && sizeof(TAcc) > 8 &&
        throw(ArgumentError("regs = 8 needs elements of at most 8 bytes, got $TAcc"))
    R == 2 && return _trmm_launch!(side, uplo, transa, diag, alpha, A, B, C, m, n, TAcc, Val(2))
    R == 4 && return _trmm_launch!(side, uplo, transa, diag, alpha, A, B, C, m, n, TAcc, Val(4))
    R == 8 && return _trmm_launch!(side, uplo, transa, diag, alpha, A, B, C, m, n, TAcc, Val(8))
    throw(ArgumentError("regs must be 2, 4 or 8, got $R"))
end

"""
    ptrmm!(side, uplo, transa, diag, alpha, A, B; work=nothing) -> B

Triangular matrix-matrix multiply, in place, with the arguments of BLAS `xTRMM`:

- `side = 'L'`: `B := alpha * op(A) * B`, with `A` of size `m×m`
- `side = 'R'`: `B := alpha * B * op(A)`, with `A` of size `n×n`

`op(A)` is `A`, `transpose(A)` or `A'` for `transa = 'N'`, `'T'` or `'C'`. Only the
`uplo` triangle of `A` (`'U'` or `'L'`) is used, and with `diag = 'U'` its diagonal
is taken to be ones instead. `alpha == 0` zeroes `B` and reads neither array. `B`
must not alias `A`.

The multiply runs from a copy of `B`. Pass an array like `B` as `work` to hold it,
and save an allocation per call.

Element types must be isbits. Does not synchronize.
"""
function ptrmm!(side::Char, uplo::Char, transa::Char, diag::Char, alpha,
                A::AbstractMatrix, B::AbstractMatrix;
                work::Union{Nothing, AbstractMatrix} = nothing)
    _ptrmm_dims(side, uplo, transa, diag, A, B, work === nothing ? B : work)
    work === B && throw(ArgumentError("ptrmm!: work must not be B"))
    isempty(B) && return B
    iszero(alpha) && return fill!(B, zero(eltype(B)))
    W = work === nothing ? similar(B) : work
    W .= B
    TRMM_KERNEL!(side, uplo, transa, diag, alpha, A, W, B)
    # Frees in queue order, so after the kernel is done with it.
    work === nothing && KernelAbstractions.unsafe_free!(W)
    return B
end

"""
    ptrmm!(side, uplo, transa, diag, alpha, A, B, C) -> C

The same into a separate `C`, leaving `B` as it was. `C` must not alias `A` or `B`,
except that `C === B` is the in-place form.
"""
function ptrmm!(side::Char, uplo::Char, transa::Char, diag::Char, alpha,
                A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix)
    C === B && return ptrmm!(side, uplo, transa, diag, alpha, A, B)
    return TRMM_KERNEL!(side, uplo, transa, diag, alpha, A, B, C)
end
