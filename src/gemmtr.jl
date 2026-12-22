export gemmtr!, GEMMTR_NAIVE!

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
the baseline that [`gemmtr!`](@ref)'s tiled kernel is measured against. An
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
    return GEMMTR_NAIVE!(uplo, transa, transb, alpha, A, B, beta, C)
end
