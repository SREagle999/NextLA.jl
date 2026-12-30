# gemmtr! spawns the three updates of the top level on separate threads when C has
# more than this many rows, by default. recgemm!'s value for the same decision; not
# tuned.
const RECGEMMTR_PARALLEL_THRESHOLD = 512

"""
    gemmtr!(uplo, transa, transb, alpha, A, B, beta, C::SymmMixedPrec;
            parallel=size(C, 1) > RECGEMMTR_PARALLEL_THRESHOLD) -> C

Computes `C = alpha * op(A) * op(B) + beta * C` in place on the stored triangle of the
`n × n` `SymmMixedPrec` `C` and returns `C`, where `op(A)` is `n × k` and `op(B)` is `k × n`.
`uplo` must be `C.uplo`. Only that triangle is computed, and reading `C` mirrors it, so the
result is the whole product only when the product is symmetric.

It walks `C`'s block tree: each leaf is a dense `gemmtr!`, and each off-diagonal block one
product with the same tiled kernel; no vendor library is called. A block stored with a scale
factor `s` holds `C / s`, so its update uses `alpha / s`. A block with less range than
`Float32` is updated in a `Float32` copy, rounded once, and stored back with its scale raised
when the update took it past `floatmax` of its type. With `parallel`, the three updates of the
top level, which are independent, run on separate threads.
"""
function gemmtr!(uplo::Char, transa::Char, transb::Char, alpha, A::AbstractMatrix,
                 B::AbstractMatrix, beta, C::SymmMixedPrec;
                 parallel::Bool=(size(C, 1) > RECGEMMTR_PARALLEL_THRESHOLD))
    _gemmtr_dims(uplo, transa, transb, A, B, C)
    uplo == C.uplo ||
        throw(ArgumentError("gemmtr!: uplo is '$uplo' but C stores its '$(C.uplo)' triangle"))
    return _recgemmtr_mixed!(transa, transb, alpha, A, B, beta, C; parallel=parallel)
end

function _recgemmtr_mixed!(transa::Char, transb::Char, alpha, A::AbstractMatrix,
                           B::AbstractMatrix, beta, C::SymmMixedPrec; parallel::Bool)
    if C.Base !== nothing
        C.Base_scale = _update_block!(C.Base, C.Base_scale) do P
            gemmtr!(C.uplo, transa, transb, alpha / C.Base_scale, A, B, beta, P)
        end
        return C
    end

    mid, n = size(C.A11, 1), C.n
    # Rows of op(A) and columns of op(B).
    A1, A2 = transa == 'N' ? (view(A, 1:mid, :), view(A, mid+1:n, :)) :
                             (view(A, :, 1:mid), view(A, :, mid+1:n))
    B1, B2 = transb == 'N' ? (view(B, :, 1:mid), view(B, :, mid+1:n)) :
                             (view(B, 1:mid, :), view(B, mid+1:n, :))

    update11() = _recgemmtr_mixed!(transa, transb, alpha, A1, B1, beta, C.A11; parallel=false)
    update22() = _recgemmtr_mixed!(transa, transb, alpha, A2, B2, beta, C.A22; parallel=false)
    function update_offdiag()
        X, Y = C.uplo == 'L' ? (A2, B1) : (A1, B2)
        k = size(A, transa == 'N' ? 2 : 1)
        C.OffDiag_scale = _update_block!(C.OffDiag, C.OffDiag_scale) do P
            _tiled!(FullC(), Val(transa), Val(transb), alpha / C.OffDiag_scale, X, Y, beta, P,
                    size(P, 1), size(P, 2), k; regs=nothing, split=nothing)
        end
    end

    if parallel
        @sync begin
            Threads.@spawn update11()
            Threads.@spawn update_offdiag()
            Threads.@spawn update22()
        end
    else
        update11()
        update_offdiag()
        update22()
    end
    return C
end
