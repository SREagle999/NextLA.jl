# gemmtr!.
#
# GEMMTR's contract is that only the `uplo` triangle of C is read and written.
# C starts random, so a write to the other triangle shows as a change there (a
# NaN would not: a stray beta*NaN writes NaN again), and the triangle is checked
# against a dense multiply.

_gemmtr_host_op(X, t) = t == 'N' ? X : t == 'T' ? transpose(X) : adjoint(X)
_gemmtr_in_host(uplo, i, j) = uplo == 'L' ? i >= j : i <= j
_gemmtr_tri(uplo, n) = [_gemmtr_in_host(uplo, i, j) for i in 1:n, j in 1:n]

function _gemmtr_case(::Type{T}, transa, transb, n, k; seed = 7) where {T}
    rng = MersenneTwister(seed)
    A = transa == 'N' ? rand(rng, T, n, k) : rand(rng, T, k, n)
    B = transb == 'N' ? rand(rng, T, k, n) : rand(rng, T, n, k)
    C = rand(rng, T, n, n)
    return A, B, C
end

_gemmtr_tol(::Type{T}) where {T} = sqrt(eps(real(T)))

# Runs f(uplo, transa, transb, alpha, A, B, beta, C) on the backend and returns
# (triangle close to the dense answer, other triangle bit-for-bit unchanged).
function _gemmtr_run(f, AT, sync, ::Type{T}, uplo, transa, transb, n, k;
                     alpha = T(1.5), beta = T(-0.5), seed = 7, beta0_nan = false) where {T}
    A, B, C = _gemmtr_case(T, transa, transb, n, k; seed)
    tri = _gemmtr_tri(uplo, n)
    beta0_nan && (C[tri] .= T(NaN))              # beta == 0 must not read them
    W = T == Float16 ? Float32 : T
    Cin = beta0_nan ? zeros(W, n, n) : W.(C)
    full = W(alpha) * _gemmtr_host_op(W.(A), transa) * _gemmtr_host_op(W.(B), transb) + W(beta) * Cin
    Cd = _to_backend(AT, copy(C))
    f(uplo, transa, transb, alpha, _to_backend(AT, A), _to_backend(AT, B), beta, Cd)
    sync(Cd)
    Ch = Array(Cd)
    tol = T == Float16 ? 2f-3 : _gemmtr_tol(T)
    tri_ok = n == 0 || isapprox(W.(Ch[tri]), full[tri]; rtol = tol)
    off_ok = Ch[.!tri] == C[.!tri]
    return tri_ok, off_ok
end

const _GEMMTR_TRANS = [(ta, tb) for ta in ('N', 'T', 'C') for tb in ('N', 'T', 'C')]

@testset "GEMMTR" begin
    for (name, AT, sync) in backends
        f64 = name == "CPU" || supports_float64(AT)
        types = f64 ? (Float32, Float64, ComplexF32, ComplexF64) : (Float32, ComplexF32)

        # Sizes straddle the tiles and blocks of the tiled kernel (16, 32, 64, 128).
        @testset "[$name] $fname $T uplo=$uplo trans=$ta$tb n=$n k=$k" for
                (fname, f) in (("gemmtr!", NextLA.gemmtr!), ("GEMMTR_NAIVE!", NextLA.GEMMTR_NAIVE!)),
                T in types, uplo in ('L', 'U'), (ta, tb) in _GEMMTR_TRANS,
                (n, k) in ((1, 1), (9, 6), (45, 37), (150, 131))
            tri_ok, off_ok = _gemmtr_run(f, AT, sync, T, uplo, ta, tb, n, k)
            @test tri_ok
            @test off_ok
        end

        # Every register block and split-K, forced, on a C with whole and partial
        # blocks of each (32, 64 and 128) and K cut unevenly (9 tiles in 2, 3, 4
        # and 7 slices).
        @testset "[$name] GEMMTR_KERNEL! regs=$regs split=$split $T uplo=$uplo trans=$ta$tb" for
                regs in (2, 4, 8), split in (1, 3, 7), T in types, uplo in ('L', 'U'),
                (ta, tb) in _GEMMTR_TRANS
            regs == 8 && sizeof(T) > 8 && continue     # rejected, see below
            f = (args...) -> NextLA.GEMMTR_KERNEL!(args...; regs, split)
            tri_ok, off_ok = _gemmtr_run(f, AT, sync, T, uplo, ta, tb, 150, 131)
            @test tri_ok
            @test off_ok
        end

        @testset "[$name] GEMMTR_KERNEL! rejects bad regs and split" begin
            A, B, C = (_to_backend(AT, rand(Float32, 4, 4)) for _ in 1:3)
            @test_throws ArgumentError NextLA.GEMMTR_KERNEL!('L', 'N', 'N', 1f0, A, B, 0f0, C; regs = 3)
            @test_throws ArgumentError NextLA.GEMMTR_KERNEL!('L', 'N', 'N', 1f0, A, B, 0f0, C; split = 0)
            if f64
                A, B, C = (_to_backend(AT, rand(ComplexF64, 4, 4)) for _ in 1:3)
                @test_throws ArgumentError NextLA.GEMMTR_KERNEL!('L', 'N', 'N', 1, A, B, 0, C; regs = 8)
            end
        end

        @testset "[$name] gemmtr! beta=0 and Float16" begin
            for uplo in ('L', 'U')
                @test all(_gemmtr_run(NextLA.gemmtr!, AT, sync, Float32, uplo, 'N', 'T', 45, 20;
                                      beta = 0f0, beta0_nan = true))
            end
            # All-Float16 accumulates in Float32: closer to the Float32 answer than
            # Float16 summation would get at k = 300.
            @test all(_gemmtr_run(NextLA.gemmtr!, AT, sync, Float16, 'L', 'N', 'N', 40, 300;
                                  alpha = Float16(1), beta = Float16(1)))
        end

        @testset "[$name] gemmtr! alpha and beta edge cases" begin
            n = 6
            C = rand(MersenneTwister(2), Float32, n, n)
            tri = _gemmtr_tri('U', n)
            Anan = _to_backend(AT, fill(NaN32, n, 3))
            Bnan = _to_backend(AT, fill(NaN32, 3, n))

            # alpha == 0 reads neither A nor B (they are NaN, so a read shows).
            Cd = _to_backend(AT, copy(C))
            NextLA.gemmtr!('U', 'N', 'N', 0f0, Anan, Bnan, 3f0, Cd); sync(Cd)
            Ch = Array(Cd)
            @test Ch[tri] ≈ 3f0 * C[tri]
            @test Ch[.!tri] == C[.!tri]

            Cd = _to_backend(AT, copy(C))
            NextLA.gemmtr!('U', 'N', 'N', 0f0, Anan, Bnan, 0f0, Cd); sync(Cd)
            Ch = Array(Cd)
            @test all(iszero, Ch[tri])
            @test Ch[.!tri] == C[.!tri]

            # beta == 0, alpha == 0 also clears NaN in the triangle.
            Cn = copy(C); Cn[tri] .= NaN32
            Cd = _to_backend(AT, Cn)
            NextLA.gemmtr!('U', 'N', 'N', 0f0, Anan, Bnan, 0f0, Cd); sync(Cd)
            @test all(iszero, Array(Cd)[tri])

            # k == 0: C := beta * C on the triangle.
            Cd = _to_backend(AT, copy(C))
            NextLA.gemmtr!('U', 'N', 'N', 1f0, _to_backend(AT, zeros(Float32, n, 0)),
                           _to_backend(AT, zeros(Float32, 0, n)), 2f0, Cd); sync(Cd)
            Ch = Array(Cd)
            @test Ch[tri] ≈ 2f0 * C[tri]
            @test Ch[.!tri] == C[.!tri]

            # n == 0 is a no-op.
            Cd = _to_backend(AT, zeros(Float32, 0, 0))
            @test size(NextLA.gemmtr!('L', 'N', 'N', 1f0, _to_backend(AT, zeros(Float32, 0, 4)),
                                      _to_backend(AT, zeros(Float32, 4, 0)), 0f0, Cd)) == (0, 0)
        end

        @testset "[$name] gemmtr! strided views" begin
            rng = MersenneTwister(1)
            n, k = 7, 5
            bigA = rand(rng, Float32, 12, 12)
            bigC = rand(rng, Float32, 12, 12)
            B = rand(rng, Float32, n, k)
            Av = bigA[3:(2 + k), 2:(1 + n)]                 # op(A) = transpose: k×n
            C0 = bigC[2:(1 + n), 4:(3 + n)]
            tri = _gemmtr_tri('L', n)
            full = transpose(Av) * transpose(B) + C0
            Ad, Cd = _to_backend(AT, bigA), _to_backend(AT, bigC)
            NextLA.gemmtr!('L', 'T', 'T', 1f0, @view(Ad[3:(2 + k), 2:(1 + n)]), _to_backend(AT, B),
                           1f0, @view(Cd[2:(1 + n), 4:(3 + n)]))
            sync(Cd)
            Ch = Array(Cd)
            @test isapprox(Ch[2:(1 + n), 4:(3 + n)][tri], full[tri]; rtol = _gemmtr_tol(Float32))
            @test Ch[2:(1 + n), 4:(3 + n)][.!tri] == C0[.!tri]
            # Outside the view, nothing changes.
            outside = trues(12, 12); outside[2:(1 + n), 4:(3 + n)] .= false
            @test Ch[outside] == bigC[outside]
        end

        @testset "[$name] gemmtr! rejects bad arguments" begin
            A = _to_backend(AT, rand(Float32, 4, 3))
            B = _to_backend(AT, rand(Float32, 3, 4))
            C = _to_backend(AT, rand(Float32, 4, 4))
            @test_throws ArgumentError NextLA.gemmtr!('X', 'N', 'N', 1f0, A, B, 0f0, C)
            @test_throws ArgumentError NextLA.gemmtr!('L', 'X', 'N', 1f0, A, B, 0f0, C)
            @test_throws ArgumentError NextLA.gemmtr!('L', 'N', 'X', 1f0, A, B, 0f0, C)
            @test_throws DimensionMismatch NextLA.gemmtr!('L', 'T', 'N', 1f0, A, B, 0f0, C)
            @test_throws DimensionMismatch NextLA.gemmtr!('L', 'N', 'T', 1f0, A, B, 0f0, C)
            @test_throws DimensionMismatch NextLA.gemmtr!('L', 'N', 'N', 1f0, A, B, 0f0,
                                                          _to_backend(AT, rand(Float32, 4, 3)))
        end
    end

    @testset "block index of the triangle" begin
        # The g-th block, g = 1, 2, ..., walks the lower triangle of blocks by
        # rows, each block once; upper is its transpose.
        nb = 120
        lower = [NextLA._triangle_block(g, Val(true)) for g in 1:(nb * (nb + 1) ÷ 2)]
        @test lower == [(r, c) for r in 1:nb for c in 1:r]
        @test [NextLA._triangle_block(g, Val(false)) for g in 1:length(lower)] == reverse.(lower)
    end

    @testset "plan" begin
        cpu = NextLA.KernelAbstractions.CPU()
        region = NextLA.TriangleC{true}()
        @test NextLA._nblocks(region, 2048, 2048, 128) == 136   # 16 blocks a side
        @test last(NextLA._tiled_plan(cpu, region, Float32, 4096, 4096, 4096)) == 1
    end

    @testset "CPU reversed views" begin
        # Negative column strides, which BLAS cannot take.
        A, B, C = _gemmtr_case(Float64, 'N', 'N', 9, 6)
        D = copy(C)
        Dv = view(D, :, 9:-1:1)
        expected = copy(Dv)
        full = 1.5 * A * view(B, :, 9:-1:1) - 0.5 * expected
        tri = _gemmtr_tri('L', 9)
        NextLA.gemmtr!('L', 'N', 'N', 1.5, A, view(B, :, 9:-1:1), -0.5, Dv)
        @test Dv[tri] ≈ full[tri]
        @test Dv[.!tri] == expected[.!tri]
    end

    @testset "rejects non-isbits element types" begin
        A = big.(rand(4, 3)); B = big.(rand(3, 4)); C = big.(rand(4, 4))
        @test_throws ArgumentError NextLA.gemmtr!('L', 'N', 'N', 1, A, B, 0, C)
    end
end
