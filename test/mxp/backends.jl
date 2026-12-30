using NextLA.MixedPrecision
# Every mixed-precision container and routine on every backend: the other files
# under test/mxp/ run on the CPU only. References are Float64 on the host.

const _MXP_LADDERS = (DataType[Float32], DataType[Float32, Float32], DataType[Float16, Float32],
                      DataType[Float16, Float16, Float32])

_mxpb_host(X) = Float64.(Array(X))
_mxpb_err(X, ref) = norm(_mxpb_host(X) - ref) / norm(ref)
_mxpb_tri(uplo, X) = uplo == 'L' ? tril(X) : triu(X)
# Storage rounding of the narrowest block, times a margin for the recursion.
_mxpb_tol(precisions) = Float16 in precisions ? 1e-2 : 1e-4

@testset "MXP backends" begin
    for (name, AT, sync) in backends, precisions in _MXP_LADDERS, n in (64, 256)
        rng = MersenneTwister(11)
        tol = _mxpb_tol(precisions)
        label = "[$name] $(join(precisions, '/')) n=$n"
        R = rand(rng, Float32, n, n)
        S = R + transpose(R)
        S64 = Float64.(S)
        dev(X) = _to_backend(AT, copy(X))

        @testset "$label round trip" begin
            @test _mxpb_err(reconstruct_matrix(FullMixedPrec(dev(R); precisions)), Float64.(R)) < tol
            for uplo in ('L', 'U')
                @test _mxpb_err(reconstruct_matrix(SymmMixedPrec(dev(S), uplo; precisions)), S64) < tol
                @test _mxpb_err(reconstruct_matrix(TriMixedPrec(dev(R), uplo; precisions)),
                                _mxpb_tri(uplo, Float64.(R))) < tol
                length(precisions) <= 2 && @test _mxpb_err(
                    reconstruct_matrix(TiledTriMixedPrec(dev(R), uplo; precisions, threshold = 24)),
                    _mxpb_tri(uplo, Float64.(R))) < tol
            end
        end

        @testset "$label symm! side=$side uplo=$uplo" for side in ('L', 'R'), uplo in ('L', 'U')
            dims = side == 'L' ? (n, 40) : (40, n)
            B, C = rand(rng, Float32, dims), rand(rng, Float32, dims)
            Cd = dev(C)
            NextLA.symm!(side, uplo, 1.5f0, SymmMixedPrec(dev(S), uplo; precisions), dev(B),
                         -0.5f0, Cd)
            sync(Cd)
            AB = side == 'L' ? S64 * Float64.(B) : Float64.(B) * S64
            @test _mxpb_err(Cd, 1.5 * AB - 0.5 * Float64.(C)) < tol
        end

        @testset "$label recgemm!" begin
            A, B = rand(rng, Float32, n, n), rand(rng, Float32, n, n)
            C = FullMixedPrec(dev(R); precisions)
            NextLA.recgemm!(1.5f0, dev(A), dev(B), 0.5f0, C)
            @test _mxpb_err(reconstruct_matrix(C), 1.5 * Float64.(A) * Float64.(B) + 0.5 * Float64.(R)) < tol
        end

        @testset "$label recsyrk! uplo=$uplo" for uplo in ('L', 'U')
            A = rand(rng, Float32, n, 40)
            C = SymmMixedPrec(dev(S), uplo; precisions)
            NextLA.recsyrk!(1.5f0, dev(A), 0.5f0, C)
            @test _mxpb_err(reconstruct_matrix(C), 1.5 * Float64.(A) * transpose(Float64.(A)) + 0.5 * S64) < tol
        end

        @testset "$label potrf_recursive! uplo=$uplo" for uplo in ('L', 'U')
            P = R * transpose(R) + n * I
            C = SymmMixedPrec(dev(P), uplo; precisions)
            NextLA.potrf_recursive!(C)
            F = _mxpb_host(reconstruct_matrix(TriMixedPrec(C)))
            @test norm((uplo == 'L' ? F * F' : F' * F) - P) / norm(P) < tol
        end

        @testset "$label lu_recursive!" begin
            G = R + 2n * I
            M = FullMixedPrec(dev(G); precisions)
            lu_recursive!(M)
            F = _mxpb_host(reconstruct_matrix(M))
            @test norm(UnitLowerTriangular(F) * UpperTriangular(F) - G) / norm(G) < tol
        end

        @testset "$label unified_rec_mixed func=$func side=$side uplo=$uplo" for
                func in ('S', 'M'), side in ('L', 'R'), uplo in ('L', 'U')
            # Diagonally dominant, so the solve does not amplify the storage rounding.
            A = _mxpb_tri(uplo, R) / n + 10I
            B = rand(rng, Float32, side == 'L' ? (n, 24) : (24, n))
            Bd = dev(B)
            MixedPrecision.unified_rec_mixed(func, side, uplo, 'N', TriMixedPrec(dev(A), uplo; precisions), Bd)
            sync(Bd)
            A64, B64 = Float64.(A), Float64.(B)
            ref = func == 'M' ? (side == 'L' ? A64 * B64 : B64 * A64) : (side == 'L' ? A64 \ B64 : B64 / A64)
            @test _mxpb_err(Bd, ref) < tol
        end

        @testset "$label gemmtr! into SymmMixedPrec uplo=$uplo" for uplo in ('L', 'U')
            C = SymmMixedPrec(dev(S), uplo; precisions)
            A, B = rand(rng, Float32, n, 40), rand(rng, Float32, 40, n)
            NextLA.gemmtr!(uplo, 'N', 'N', 1f0, dev(A), dev(B), 1f0, C)
            @test _mxpb_err(_mxpb_tri(uplo, Array(reconstruct_matrix(C))),
                            _mxpb_tri(uplo, Float64.(A) * Float64.(B) + S64)) < tol
        end
    end
end
