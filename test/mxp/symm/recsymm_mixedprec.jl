using NextLA.MixedPrecision
# symm! with a SymmMixedPrec A. CPU only. The expected value uses reconstruct_matrix, so the
# rounding of A into its storage types is not counted as error.

@testset "SYMM mixed precision [CPU]" begin
    Random.seed!(2061)

    _expected(side, alpha, S, B, beta, C) =
        side == 'L' ? alpha * S * B + beta * C : alpha * B * S + beta * C

    function _case(::Type{T}, side, n, precisions, uplo; k = 7) where {T}
        R = rand(Float32, n, n)
        mp = SymmMixedPrec(R + transpose(R), uplo; precisions)
        dims = side == 'L' ? (n, k) : (k, n)
        return mp, T.(rand(Float32, dims)), T.(rand(Float32, dims))
    end

    @testset "$precisions n=$n side=$side uplo=$uplo" for precisions in
            (DataType[Float32], DataType[Float32, Float32], DataType[Float16, Float32],
             DataType[Float16, Float16, Float32]),
            n in (1, 32, 45), side in ('L', 'R'), uplo in ('L', 'U')
        mp, B, C = _case(Float32, side, n, precisions, uplo)
        S = Float32.(reconstruct_matrix(mp))
        expected = _expected(side, 1.5f0, S, B, -0.5f0, C)
        @test NextLA.symm!(side, uplo, 1.5f0, mp, B, -0.5f0, C) === C
        @test C ≈ expected rtol=1e-5
    end

    # 150 terms or more in each entry: summed in Float16 this misses by more than rtol.
    @testset "all Float16 sums in Float32, side=$side uplo=$uplo" for side in ('L', 'R'),
                                                                     uplo in ('L', 'U')
        mp, B, C = _case(Float16, side, 300, DataType[Float16, Float16], uplo)
        S = Float32.(reconstruct_matrix(mp))
        expected = _expected(side, 1f0, S, Float32.(B), 1f0, Float32.(C))
        NextLA.symm!(side, uplo, Float16(1), mp, B, Float16(1), C)
        @test Float32.(C) ≈ expected rtol=1f-3
    end

    @testset "a scaled block multiplies alpha by its scale" begin
        A = ones(Float64, 8, 8)
        A[5:8, 1:4] .= 1.0e5
        A[1:4, 5:8] .= 1.0e5
        mp = SymmMixedPrec(A, 'L'; precisions = DataType[Float16, Float64])
        @test mp.OffDiag_scale != 1
        B = rand(8, 3)
        C = zeros(8, 3)
        NextLA.symm!('L', 'L', 1.0, mp, B, 0.0, C)
        @test C ≈ reconstruct_matrix(mp) * B rtol=1e-10
    end

    @testset "parallel and sequential agree, side=$side" for side in ('L', 'R')
        mp, B, C = _case(Float32, side, 45, DataType[Float16, Float32], 'L')
        seq, par = copy(C), copy(C)
        NextLA.symm!(side, 'L', 1.5f0, mp, B, -0.5f0, seq; parallel=false)
        NextLA.symm!(side, 'L', 1.5f0, mp, B, -0.5f0, par; parallel=true)
        @test seq ≈ par rtol=1e-6
    end

    @testset "alpha and beta zero" begin
        mp, B, C = _case(Float32, 'L', 16, DataType[Float32, Float32], 'L')
        S = reconstruct_matrix(mp)

        D = fill(NaN32, size(C))
        NextLA.symm!('L', 'L', 1f0, mp, B, 0f0, D)
        @test D ≈ S * B

        D = copy(C)
        NextLA.symm!('L', 'L', 0f0, mp, fill(NaN32, size(B)), 3f0, D)
        @test D ≈ 3f0 * C
    end

    @testset "rejects bad arguments" begin
        mp = SymmMixedPrec(rand(8, 8), 'L'; precisions = DataType[Float64])
        @test_throws ArgumentError NextLA.symm!('L', 'U', 1.0, mp, rand(8, 3), 0.0, zeros(8, 3))
        @test_throws DimensionMismatch NextLA.symm!('L', 'L', 1.0, mp, rand(7, 3), 0.0,
                                                    zeros(7, 3))
    end
end
