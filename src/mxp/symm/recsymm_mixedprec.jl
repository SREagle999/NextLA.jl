# symm! spawns the two halves of the top level on separate threads when A has more
# than this many rows, by default. recgemm!'s value for the same decision; not tuned.
const RECSYMM_PARALLEL_THRESHOLD = 512

"""
    symm!(side, uplo, alpha, A::SymmMixedPrec, B, beta, C;
          parallel=size(A, 1) > RECSYMM_PARALLEL_THRESHOLD) -> C

Computes `C = alpha * A * B + beta * C` (`side = 'L'`) or `C = alpha * B * A + beta * C`
(`side = 'R'`) in place and returns `C`, for `m × n` `B` and `C` and a `SymmMixedPrec` `A`.
`uplo` must be `A.uplo`. It walks `A`'s block tree: each leaf is a dense `symm!`, and each
off-diagonal block takes two products with the same tiled kernel, one as stored and one
transposed; no vendor library is called. A block stored with a scale factor `s` holds
`A / s`, so its products use `alpha * s`. A `C` narrower than `Float32` is summed in a
`Float32` copy and rounded once, on store. With `parallel`, the two halves of `C` at the top
level, which are independent, run on separate threads.
"""
function symm!(side::Char, uplo::Char, alpha, A::SymmMixedPrec, B::AbstractMatrix, beta,
               C::AbstractMatrix; parallel::Bool=(size(A, 1) > RECSYMM_PARALLEL_THRESHOLD))
    _symm_dims(side, uplo, A, B, C)
    uplo == A.uplo ||
        throw(ArgumentError("symm!: uplo is '$uplo' but A stores its '$(A.uplo)' triangle"))
    isempty(C) && return C
    iszero(alpha) && return _scale!(FullC(), beta, C)
    sizeof(eltype(C)) < sizeof(Float32) ||
        return _recsymm_mixed!(side, alpha, A, B, beta, C; parallel=parallel)

    # The dense kernel widens only an all-Float16 or all-BFloat16 call, and the tree makes
    # several calls on each block of C, so the whole sum is kept wide here.
    W = similar(C, Float32)
    W .= C
    _recsymm_mixed!(side, alpha, A, B, beta, W; parallel=parallel)
    C .= W
    return C
end

function _recsymm_mixed!(side::Char, alpha, A::SymmMixedPrec, B::AbstractMatrix, beta,
                         C::AbstractMatrix; parallel::Bool)
    if A.Base !== nothing
        return symm!(side, A.uplo, alpha * A.Base_scale, A.Base, B, beta, C)
    end

    mid, n = size(A.A11, 1), A.n
    halves(X) = side == 'L' ? (view(X, 1:mid, :), view(X, mid+1:n, :)) :
                              (view(X, :, 1:mid), view(X, :, mid+1:n))
    B1, B2 = halves(B)
    C1, C2 = halves(C)
    A21, A12 = A.uplo == 'L' ? (A.OffDiag, transpose(A.OffDiag)) :
                               (transpose(A.OffDiag), A.OffDiag)
    # The off-diagonal block of A that multiplies into C1, and the one into C2.
    into1, into2 = side == 'L' ? (A12, A21) : (A21, A12)
    a = alpha * A.OffDiag_scale

    function update1()
        _recsymm_mixed!(side, alpha, A.A11, B1, beta, C1; parallel=false)
        _offdiag_gemm!(side, a, into1, B2, C1)
    end
    function update2()
        _recsymm_mixed!(side, alpha, A.A22, B2, beta, C2; parallel=false)
        _offdiag_gemm!(side, a, into2, B1, C2)
    end

    if parallel
        @sync begin
            Threads.@spawn update1()
            Threads.@spawn update2()
        end
    else
        update1()
        update2()
    end
    return C
end

# C += alpha * block * X (side 'L') or alpha * X * block (side 'R'), with the tiled kernel of
# symm! and no vendor BLAS. It reads a transposed block, a view and a type other than C's in
# place, so nothing is copied.
function _offdiag_gemm!(side::Char, alpha, block::AbstractMatrix, X::AbstractMatrix,
                        C::AbstractMatrix)
    stored, trans = _untranspose(block)
    m, n = size(C)
    if side == 'L'
        return _tiled!(FullC(), Val(trans), Val('N'), alpha, stored, X, true, C, m, n, size(X, 1);
                       regs=nothing, split=nothing)
    end
    return _tiled!(FullC(), Val('N'), Val(trans), alpha, X, stored, true, C, m, n, size(X, 2);
                   regs=nothing, split=nothing)
end
