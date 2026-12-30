using NextLA.MixedPrecision
# gemmtr! into a SymmMixedPrec C. CPU only. Compares the stored triangle, since the products
# are not symmetric.

@testset "GEMMTR mixed precision [CPU]" begin
    Random.seed!(2063)

    _tri(uplo, X) = uplo == 'L' ? tril(X) : triu(X)
    _op(trans, X) = trans == 'N' ? X : transpose(X)
    _operand(trans, rows, cols) = trans == 'N' ? rand(Float32, rows, cols) : rand(Float32, cols, rows)
    _stored_err(uplo, mp, expected) =
        norm(_tri(uplo, reconstruct_matrix(mp) - expected)) / norm(_tri(uplo, expected))

    @testset "$precisions n=$n uplo=$uplo trans=$ta$tb" for precisions in
            (DataType[Float32], DataType[Float32, Float32], DataType[Float16, Float32],
             DataType[Float16, Float16, Float32]),
            n in (1, 32, 45), uplo in ('L', 'U'), ta in ('N', 'T'), tb in ('N', 'T')
        A, B = _operand(ta, n, 7), _operand(tb, 7, n)
        C = rand(Float32, n, n)
        C += transpose(C)
        mp = SymmMixedPrec(C, uplo; precisions)
        expected = 1.5f0 * _op(ta, A) * _op(tb, B) - 0.5f0 * C
        @test NextLA.gemmtr!(uplo, ta, tb, 1.5f0, A, B, -0.5f0, mp) === mp
        @test _stored_err(uplo, mp, expected) < (Float16 in precisions ? 2e-3 : 1e-5)
    end

    # Float32 operands do not trigger the dense kernel's widening; summed in Float16,
    # 300 terms miss by more than the tolerance.
    @testset "Float16 leaves sum in Float32, uplo=$uplo" for uplo in ('L', 'U')
        n, k = 24, 300
        A, B = rand(Float32, n, k), rand(Float32, k, n)
        mp = SymmMixedPrec(zeros(Float32, n, n), uplo; precisions = DataType[Float16])
        NextLA.gemmtr!(uplo, 'N', 'N', 1f0, A, B, 0f0, mp)
        @test _stored_err(uplo, mp, A * B) < 5e-4
    end

    @testset "a scaled block takes alpha divided by its scale" begin
        C = ones(8, 8)
        C[5:8, 1:4] .= 1.0e5
        C[1:4, 5:8] .= 1.0e5
        mp = SymmMixedPrec(C, 'L'; precisions = DataType[Float16, Float64])
        @test mp.OffDiag_scale != 1
        A, B = 100 * rand(8, 4), 100 * rand(4, 8)
        NextLA.gemmtr!('L', 'N', 'N', -1.0, A, B, 1.0, mp)
        @test _stored_err('L', mp, C - A * B) < 2e-3
    end

    @testset "an update past floatmax raises the scale, uplo=$uplo" for uplo in ('L', 'U')
        A, B = fill(500f0, 8, 4), fill(500f0, 4, 8)        # A * B is 1e6 everywhere
        mp = SymmMixedPrec(ones(Float32, 8, 8), uplo; precisions = DataType[Float16, Float16])
        NextLA.gemmtr!(uplo, 'N', 'N', 1f0, A, B, 1f0, mp)
        @test mp.OffDiag_scale > 1
        @test mp.A11.Base_scale > 1
        # reconstruct_matrix returns Float16, which cannot hold the values.
        @test Float32.(mp.OffDiag) .* mp.OffDiag_scale ≈ fill(1f6 + 1, 4, 4) rtol=1e-3
        @test _tri(uplo, Float32.(mp.A22.Base) .* mp.A22.Base_scale) ≈
              _tri(uplo, fill(1f6 + 1, 4, 4)) rtol=1e-3
    end

    @testset "alpha and beta zero" begin
        n = 16
        A, B = rand(Float32, n, 5), rand(Float32, 5, n)
        C = rand(Float32, n, n)
        C += transpose(C)
        precisions = DataType[Float32, Float32]

        mp = SymmMixedPrec(C, 'L'; precisions)
        mp.OffDiag .= NaN32
        NextLA.gemmtr!('L', 'N', 'N', 1f0, A, B, 0f0, mp)
        @test _stored_err('L', mp, A * B) < 1e-5

        mp = SymmMixedPrec(C, 'L'; precisions)
        NextLA.gemmtr!('L', 'N', 'N', 0f0, fill(NaN32, n, 5), B, 3f0, mp)
        @test _stored_err('L', mp, 3 * C) < 1e-5
    end

    @testset "parallel and sequential agree" begin
        n = 45
        A, B = rand(Float32, n, 7), rand(Float32, 7, n)
        C = rand(Float32, n, n)
        C += transpose(C)
        seq, par = (SymmMixedPrec(C, 'L'; precisions = DataType[Float16, Float32]) for _ in 1:2)
        NextLA.gemmtr!('L', 'N', 'N', 1f0, A, B, 1f0, seq; parallel=false)
        NextLA.gemmtr!('L', 'N', 'N', 1f0, A, B, 1f0, par; parallel=true)
        @test reconstruct_matrix(seq) ≈ reconstruct_matrix(par) rtol=1e-6
    end

    @testset "rejects bad arguments" begin
        mp = SymmMixedPrec(rand(8, 8), 'L'; precisions = DataType[Float64])
        @test_throws ArgumentError NextLA.gemmtr!('U', 'N', 'N', 1.0, rand(8, 3), rand(3, 8), 0.0, mp)
        @test_throws DimensionMismatch NextLA.gemmtr!('L', 'N', 'N', 1.0, rand(7, 3), rand(3, 8), 0.0, mp)
    end
end
