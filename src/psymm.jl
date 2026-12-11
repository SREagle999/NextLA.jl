export symm!, SYMM_KERNEL!

# Symmetric matrix-matrix multiply, reading only the `uplo` triangle of A.
# KernelAbstractions only: no BLAS or vendor library is called.
# symm! is one launch of the tiled kernel.

# Validates and returns (m, n, k): C and B are m×n, A is k×k.
# Thwese are based on previous files, although they may not be strictly necessary.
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
    # Required by @localmem.
    isbitstype(eltype(C)) ||
        throw(ArgumentError("symm!: element type $(eltype(C)) is not isbits"))
    return m, n, k
end

# C := beta*C. beta == 0 overwrites, clearing any NaN in C.
function _symm_scale!(beta, C::AbstractMatrix)
    if iszero(beta)
        fill!(C, zero(eltype(C)))
    elseif !isone(beta)
        C .*= beta
    end
    return C
end

# A[r, c] of the full symmetric matrix, read from the stored triangle only.
@inline _sym_at(A, r, c, lower::Bool) =
    (lower ? r >= c : r <= c) ? (@inbounds A[r, c]) : (@inbounds A[c, r])

# The tiled matmul of src/gemm/matmul.jl, with A's missing triangle mirrored
# during the tile load.
#   left:  C (N×M) = alpha * A (N×N) * B + beta * C,  R = N
#   right: C (N×M) = alpha * B * A (M×M) + beta * C,  R = M
# I and J are recomputed after each @synchronize because plain locals do not
# survive one on the CPU backend.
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
                @inbounds tmp = muladd(tile1[i, k], tile2[k, j], tmp)
            end
            outval[1] += tmp
        end

        @synchronize
    end

    I = (gi - 1) * TS + i
    J = (gj - 1) * TS + j
    if I <= N && J <= M
        acc = alpha * outval[1]
        # beta == 0 must not read C.
        @inbounds C[I, J] = iszero(beta) ? acc : muladd(beta, C[I, J], acc)
    end
end

"""
    SYMM_KERNEL!(side, uplo, alpha, A, B, beta, C) -> C

The kernel launch behind [`symm!`](@ref). Element types must be isbits. An
all-`Float16` call accumulates in `Float32`. Does not synchronize.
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

"""
    symm!(side, uplo, alpha, A, B, beta, C) -> C

Symmetric matrix-matrix multiply, in place, for `m×n` `B` and `C`:

- `side = 'L'`: `C := alpha * A * B + beta * C`, with `A` of size `m×m`
- `side = 'R'`: `C := alpha * B * A + beta * C`, with `A` of size `n×n`

Only the `uplo` triangle of `A` (`'U'` or `'L'`) is read. `alpha == 0` reads
neither `A` nor `B`; `beta == 0` overwrites `C` without reading it. `C` must not
alias `A` or `B`. Complex `A` is symmetric, not Hermitian.

Element types must be isbits. Does not synchronize.
"""
function symm!(side::Char, uplo::Char, alpha, A::AbstractMatrix,
               B::AbstractMatrix, beta, C::AbstractMatrix)
    return SYMM_KERNEL!(side, uplo, alpha, A, B, beta, C)
end