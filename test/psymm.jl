# symm! and psymm!.
#
# SYMM's contract is that only the `uplo` triangle of A is read. Testing with a
# symmetric A cannot tell a correct SYMM from a GEMM on A, so the unused
# triangle here is filled with NaN: any read of it poisons C.

# A copy of `S` with the triangle opposite `uplo` (diagonal excluded) set to NaN.
function _symm_poisoned(uplo::Char, S::AbstractMatrix{T}) where {T}
    A = copy(S)
    n = size(A, 1)
    for j in 1:n, i in 1:n
        if (uplo == 'L' && i < j) || (uplo == 'U' && i > j)
            A[i, j] = T(NaN)
        end
    end
    return A
end

function _symm_case(::Type{T}, side, m, n; seed = 7) where {T}
    rng = MersenneTwister(seed)
    k = side == 'L' ? m : n
    R = rand(rng, T, k, k)
    S = R + transpose(R)                      # symmetric, not Hermitian
    B = rand(rng, T, m, n)
    C = rand(rng, T, m, n)
    return S, B, C
end

_symm_expected(side, alpha, S, B, beta, C) =
    side == 'L' ? alpha * S * B + beta * C : alpha * B * S + beta * C

_symm_tol(::Type{T}) where {T} = sqrt(eps(real(T)))

@testset "SYMM" begin
    for (name, AT, sync) in backends
        f64 = name == "CPU" || supports_float64(AT)
        types = f64 ? (Float32, Float64, ComplexF32, ComplexF64) : (Float32, ComplexF32)

        @testset "[$name] symm! $T side=$side uplo=$uplo" for T in types,
                                                              side in ('L', 'R'),
                                                              uplo in ('L', 'U')
            S, B, C = _symm_case(T, side, 9, 6)
            alpha, beta = T(1.5), T(-0.5)
            expected = _symm_expected(side, alpha, S, B, beta, C)

            Ad = _to_backend(AT, _symm_poisoned(uplo, S))
            Bd = _to_backend(AT, copy(B))
            Cd = _to_backend(AT, copy(C))
            NextLA.symm!(side, uplo, alpha, Ad, Bd, beta, Cd)
            sync(Cd)
            @test isapprox(Array(Cd), expected; rtol = _symm_tol(T))
            @test Array(Bd) == B                # B is read-only
        end

        # A small threshold forces several levels of recursion, odd splits
        # included (13 -> 8 + 5 -> ...).
        @testset "[$name] psymm! $T side=$side uplo=$uplo m=$m n=$n" for T in types,
                                                                     side in ('L', 'R'),
                                                                     uplo in ('L', 'U'),
                                                                     (m, n) in ((13, 7), (16, 16), (5, 21))
            S, B, C = _symm_case(T, side, m, n)
            alpha, beta = T(0.75), T(2)
            expected = _symm_expected(side, alpha, S, B, beta, C)

            Ad = _to_backend(AT, _symm_poisoned(uplo, S))
            Bd = _to_backend(AT, copy(B))
            Cd = _to_backend(AT, copy(C))
            NextLA.psymm!(side, uplo, alpha, Ad, Bd, beta, Cd, 4)
            sync(Cd)
            @test isapprox(Array(Cd), expected; rtol = _symm_tol(T))
        end

        # NextLA's own tiled kernel: the fused symmetric tile load, alone and as
        # the leaves under GEMM_ADD! off the diagonal. Sizes straddle TILE_DIM
        # (32) so partial tiles and the mirror across a tile edge are both hit.
        @testset "[$name] SYMM_KERNEL! / psymm! across tiles $T side=$side uplo=$uplo" for T in types,
                                                                                          side in ('L', 'R'),
                                                                                          uplo in ('L', 'U')
            S, B, C = _symm_case(T, side, 45, 37)
            alpha, beta = T(1.25), T(-0.5)
            expected = _symm_expected(side, alpha, S, B, beta, C)
            Ad = _to_backend(AT, _symm_poisoned(uplo, S))
            Bd = _to_backend(AT, copy(B))

            Cd = _to_backend(AT, copy(C))
            NextLA.SYMM_KERNEL!(side, uplo, alpha, Ad, Bd, beta, Cd); sync(Cd)
            @test isapprox(Array(Cd), expected; rtol = _symm_tol(T))

            Cd = _to_backend(AT, copy(C))
            NextLA.psymm!(side, uplo, alpha, Ad, Bd, beta, Cd, 8); sync(Cd)
            @test isapprox(Array(Cd), expected; rtol = _symm_tol(T))
        end

        @testset "[$name] SYMM_KERNEL! beta=0 and Float16" begin
            S, B, _ = _symm_case(Float32, 'L', 33, 5)
            Cd = _to_backend(AT, fill(NaN32, 33, 5))
            NextLA.SYMM_KERNEL!('L', 'U', 1f0, _to_backend(AT, _symm_poisoned('U', S)),
                                _to_backend(AT, B), 0f0, Cd); sync(Cd)
            @test isapprox(Array(Cd), S * B; rtol = _symm_tol(Float32))

            # All-Float16 accumulates in Float32: closer to the Float32 answer
            # than Float16 summation would get at k = 300.
            S, B, C = _symm_case(Float16, 'L', 300, 4)
            expected = Float32.(S) * Float32.(B) + Float32.(C)
            Cd = _to_backend(AT, copy(C))
            NextLA.SYMM_KERNEL!('L', 'L', Float16(1), _to_backend(AT, _symm_poisoned('L', S)),
                                _to_backend(AT, B), Float16(1), Cd); sync(Cd)
            @test isapprox(Float32.(Array(Cd)), expected; rtol = 2f-3)
        end

        @testset "[$name] alpha and beta edge cases" begin
            S, B, C = _symm_case(Float32, 'L', 6, 4)
            Ad = _to_backend(AT, _symm_poisoned('L', S))
            Bd = _to_backend(AT, copy(B))

            # beta == 0 overwrites C without reading it: NaN in C must not survive.
            Cd = _to_backend(AT, fill(NaN32, 6, 4))
            NextLA.symm!('L', 'L', 1f0, Ad, Bd, 0f0, Cd); sync(Cd)
            @test isapprox(Array(Cd), S * B; rtol = _symm_tol(Float32))

            # alpha == 0 reads neither A nor B (A is NaN-poisoned, so a read shows).
            Cd = _to_backend(AT, copy(C))
            NextLA.symm!('L', 'L', 0f0, Ad, Bd, 3f0, Cd); sync(Cd)
            @test Array(Cd) ≈ 3f0 * C

            Cd = _to_backend(AT, copy(C))
            NextLA.psymm!('L', 'L', 0f0, Ad, Bd, 0f0, Cd); sync(Cd)
            @test all(iszero, Array(Cd))

            # beta == 0 through the recursion, on both sides: each half of C has a
            # first write that must clear its NaN.
            for side in ('L', 'R')
                S, B, _ = _symm_case(Float32, side, 45, 37)
                Cd = _to_backend(AT, fill(NaN32, 45, 37))
                NextLA.psymm!(side, 'L', 1f0, _to_backend(AT, _symm_poisoned('L', S)),
                              _to_backend(AT, B), 0f0, Cd, 8); sync(Cd)
                @test isapprox(Array(Cd), side == 'L' ? S * B : B * S;
                               rtol = _symm_tol(Float32))
            end
        end

        @testset "[$name] strided views" begin
            S, B, C = _symm_case(Float32, 'R', 5, 6)
            big = rand(MersenneTwister(1), Float32, 10, 10)
            big[3:8, 2:7] .= _symm_poisoned('U', S)
            expected = _symm_expected('R', 1f0, S, B, 1f0, C)

            Ad = _to_backend(AT, big)
            Bd = _to_backend(AT, copy(B))
            Cd = _to_backend(AT, copy(C))
            NextLA.psymm!('R', 'U', 1f0, @view(Ad[3:8, 2:7]), Bd, 1f0, Cd, 2)
            sync(Cd)
            @test isapprox(Array(Cd), expected; rtol = _symm_tol(Float32))
        end

        @testset "[$name] symm! Float16" begin
            S, B, C = _symm_case(Float16, 'L', 7, 5)
            expected = _symm_expected('L', 1f0, Float32.(S), Float32.(B), 1f0, Float32.(C))
            Ad = _to_backend(AT, _symm_poisoned('U', S))
            Bd = _to_backend(AT, copy(B))
            Cd = _to_backend(AT, copy(C))
            NextLA.symm!('L', 'U', Float16(1), Ad, Bd, Float16(1), Cd)
            sync(Cd)
            @test isapprox(Float32.(Array(Cd)), expected; rtol = 1f-2)
        end

        @testset "[$name] rejects bad arguments" begin
            A = _to_backend(AT, rand(Float32, 4, 4))
            B = _to_backend(AT, rand(Float32, 4, 3))
            C = _to_backend(AT, rand(Float32, 4, 3))
            @test_throws ArgumentError NextLA.symm!('X', 'L', 1f0, A, B, 0f0, C)
            @test_throws ArgumentError NextLA.symm!('L', 'X', 1f0, A, B, 0f0, C)
            @test_throws DimensionMismatch NextLA.symm!('R', 'L', 1f0, A, B, 0f0, C)
            @test_throws DimensionMismatch NextLA.symm!('L', 'L', 1f0, A, B,
                                                        0f0, _to_backend(AT, rand(Float32, 4, 4)))
            @test_throws ArgumentError NextLA.psymm!('L', 'L', 1f0, A, B, 0f0, C, 0)
        end
    end

    @testset "CPU reversed views" begin
        # Negative column strides, which BLAS cannot take.
        S, B, C = _symm_case(Float64, 'L', 9, 6)
        A = _symm_poisoned('L', S)
        for f! in (NextLA.symm!, (args...) -> NextLA.psymm!(args..., 4))
            D = copy(C)
            f!('L', 'L', 1.5, A, view(B, :, 6:-1:1), -0.5, view(D, :, 6:-1:1))
            @test D ≈ 1.5 * S * B - 0.5 * C
        end
    end

    @testset "rejects non-isbits element types" begin
        A = big.(rand(4, 4)); B = big.(rand(4, 3)); C = big.(rand(4, 3))
        @test_throws ArgumentError NextLA.symm!('L', 'L', 1, A, B, 0, C)
        @test_throws ArgumentError NextLA.psymm!('L', 'L', 1, A, B, 0, C, 2)
    end
end
