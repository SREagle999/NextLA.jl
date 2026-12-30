export symm!, SYMM_KERNEL!

# Symmetric matrix-matrix multiply, reading only the `uplo` triangle of A.
# KernelAbstractions only: no BLAS or vendor library is called. The kernel is the
# one in tiled.jl, over all of C, with A read as a symmetric operand.

# Validates and returns (m, n, k): C and B are m×n, A is k×k.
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
        throw(DimensionMismatch(
            "symm!: A is $(size(A)) but side='$side' needs $k×$k for C of size $(size(C))"))
    # @localmem holds TAcc, which is isbits exactly when eltype(C) is.
    isbitstype(eltype(C)) ||
        throw(ArgumentError("symm!: element type $(eltype(C)) is not isbits"))
    return m, n, k
end

"""
    SYMM_KERNEL!(side, uplo, alpha, A, B, beta, C; regs=nothing, split=nothing) -> C

The kernel launch behind [`symm!`](@ref). Element types must be isbits. An
all-`Float16` or all-`BFloat16` call accumulates in `Float32`. Does not synchronize.

`regs` (2, 4 or 8) is the side of the block of `C` each work-item keeps in
registers; 8 needs elements of at most 8 bytes. `split` is the number of slices K
is cut into (split-K): each slice's partial sums go to a workspace of
`m×n×split` elements, which a second kernel adds into `C`. By default both follow
from the sizes and the element type: on a GPU, when `C` has too few blocks to fill
the device, K is split rather than `regs` lowered.
"""
function SYMM_KERNEL!(side::Char, uplo::Char, alpha, A::AbstractMatrix,
                      B::AbstractMatrix, beta, C::AbstractMatrix;
                      regs::Union{Nothing, Int} = nothing,
                      split::Union{Nothing, Int} = nothing)
    m, n, k = _symm_dims(side, uplo, A, B, C)
    side == 'L' &&
        return _tiled!(FullC(), Val(uplo), Val('N'), alpha, A, B, beta, C, m, n, k; regs, split)
    return _tiled!(FullC(), Val('N'), Val(uplo), alpha, B, A, beta, C, m, n, k; regs, split)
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