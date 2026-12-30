export gemmtr!, GEMMTR_KERNEL!, GEMMTR_NAIVE!

# General matrix-matrix multiply that updates one triangle of C (BLAS ?gemmtr,
# formerly ?gemmt):
#   C := alpha * op(A) * op(B) + beta * C,  only the `uplo` triangle of C
# with C n×n, op(A) n×k, op(B) k×n, and op(X) = X, transpose(X) or adjoint(X)
# for trans = 'N', 'T' or 'C'. The other triangle of C is neither read nor
# written. KernelAbstractions only: no BLAS or vendor library is called. The
# kernel behind gemmtr! is the one in tiled.jl, over a triangle of C.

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

# One work-item per element of C, the full n×n grid launched; work-items outside
# the triangle return at once. Each reads a row of op(A) and a column of op(B)
# straight from global memory.
@kernel function gemmtr_naive_kernel!(C, @Const(A), @Const(B), k::Int, ::Type{TAcc}, alpha, beta,
                                      region, formA::Val, formB::Val) where {TAcc}
    I, J = @index(Global, NTuple)
    if _in(region, I, J)
        acc = zero(TAcc)
        for l in 1:k
            a = TAcc(_opload(A, I, l, formA))
            b = TAcc(_opload(B, l, J, formB))
            acc = muladd(a, b, acc)
        end
        v = alpha * acc
        # beta == 0 must not read C.
        @inbounds C[I, J] = iszero(beta) ? v : muladd(beta, TAcc(C[I, J]), v)
    end
end

"""
    GEMMTR_NAIVE!(uplo, transa, transb, alpha, A, B, beta, C) -> C

The naive parallel GEMMTR: one work-item per element of `C`, no tiling. Kept as
the baseline that [`GEMMTR_KERNEL!`](@ref) is measured against. An all-`Float16` or
all-`BFloat16` call accumulates in `Float32`. Does not synchronize.
"""
function GEMMTR_NAIVE!(uplo::Char, transa::Char, transb::Char, alpha, A::AbstractMatrix,
                       B::AbstractMatrix, beta, C::AbstractMatrix)
    n, k = _gemmtr_dims(uplo, transa, transb, A, B, C)
    n == 0 && return C
    region = TriangleC{uplo == 'L'}()
    (iszero(alpha) || k == 0) && return _scale!(region, beta, C)
    TAcc = _needs_wide_accum(A, B, C) ? Float32 : eltype(C)
    backend = KernelAbstractions.get_backend(C)
    gemmtr_naive_kernel!(backend, (16, 16))(C, A, B, k, TAcc, TAcc(alpha), TAcc(beta),
        region, Val(transa), Val(transb); ndrange = (n, n))
    return C
end

"""
    GEMMTR_KERNEL!(uplo, transa, transb, alpha, A, B, beta, C; regs=nothing, split=nothing) -> C

The tiled kernel behind [`gemmtr!`](@ref). Element types must be isbits. An
all-`Float16` or all-`BFloat16` call accumulates in `Float32`. Does not synchronize.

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
    return _tiled!(TriangleC{uplo == 'L'}(), Val(transa), Val(transb), alpha, A, B, beta, C,
                   n, n, k; regs, split)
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
