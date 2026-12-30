# The tiled kernel behind symm! and gemmtr! (src/tiled.jl), where symm.jl and
# gemmtr.jl leave gaps: split-K of symm!, the default plan at sizes that reach
# regs = 4 and 8, accuracy against Float64 over several seeds of signed data, and
# operands whose element types differ. Uses the helpers of those two files.

# Relative Frobenius error in Float64.
_tiled_err(X, ref) = norm(Float64.(X) - ref) / norm(ref)

# The host's Float64 answers for C := 1.5 * op(A) * op(B) - 0.5 * C.
_tiled_ref(L, R, C) = 1.5 * Float64.(L) * Float64.(R) - 0.5 * Float64.(C)

@testset "TILED" begin
    for (name, AT, sync) in backends
        f64 = name == "CPU" || supports_float64(AT)
        types = f64 ? (Float32, ComplexF64) : (Float32, ComplexF32)

        # K = 150 or 131 cut unevenly; symm.jl covers split = 1.
        @testset "[$name] SYMM_KERNEL! regs=$regs split=$split $T side=$side uplo=$uplo" for
                regs in (2, 4, 8), split in (3, 7), T in types, side in ('L', 'R'),
                uplo in ('L', 'U')
            regs == 8 && sizeof(T) > 8 && continue     # rejected by the kernel
            S, B, C = _symm_case(T, side, 150, 131)
            expected = _symm_expected(side, T(1.25), S, B, T(-0.5), C)
            Cd = _to_backend(AT, copy(C))
            NextLA.SYMM_KERNEL!(side, uplo, T(1.25), _to_backend(AT, _symm_poisoned(uplo, S)),
                                _to_backend(AT, B), T(-0.5), Cd; regs, split)
            sync(Cd)
            @test isapprox(Array(Cd), expected; rtol = _symm_tol(T))
        end

        @testset "[$name] SYMM_KERNEL! rejects split = 0" begin
            A, B, C = (_to_backend(AT, ones(Float32, 4, 4)) for _ in 1:3)
            @test_throws ArgumentError NextLA.SYMM_KERNEL!('L', 'L', 1f0, A, B, 0f0, C; split = 0)
        end

        # The default plan, on signed data: sums cancel, so an accumulation that is
        # too narrow shows, as it need not on the uniform [0, 1) data elsewhere.
        # Sizes: unsplit and split K, whole and partial blocks.
        sizes = name == "CPU" ? ((200, 170),) : ((200, 170), (520, 900), (1100, 300), (2050, 1030))
        @testset "[$name] Float32 against Float64, n=$n k=$k seed=$seed" for (n, k) in sizes,
                                                                            seed in 1:3
            rng = MersenneTwister(seed)
            R = randn(rng, Float32, n, n)
            S = R + transpose(R)
            for side in ('L', 'R'), uplo in ('L', 'U')
                B = side == 'L' ? randn(rng, Float32, n, k) : randn(rng, Float32, k, n)
                C = randn(rng, Float32, size(B))
                Cd = _to_backend(AT, copy(C))
                NextLA.symm!(side, uplo, 1.5f0, _to_backend(AT, _symm_poisoned(uplo, S)),
                             _to_backend(AT, B), -0.5f0, Cd)
                sync(Cd)
                @test _tiled_err(Array(Cd), side == 'L' ? _tiled_ref(S, B, C) : _tiled_ref(B, S, C)) < 1e-5
            end
            A, B = randn(rng, Float32, n, k), randn(rng, Float32, n, k)
            C = randn(rng, Float32, n, n)
            ref = _tiled_ref(A, transpose(B), C)
            for uplo in ('L', 'U')
                tri = _gemmtr_tri(uplo, n)
                Cd = _to_backend(AT, copy(C))
                NextLA.gemmtr!(uplo, 'N', 'T', 1.5f0, _to_backend(AT, A), _to_backend(AT, B),
                               -0.5f0, Cd)
                sync(Cd)
                Ch = Array(Cd)
                @test _tiled_err(Ch[tri], ref[tri]) < 1e-5
                @test Ch[.!tri] == C[.!tri]
            end
        end

        # Operands stored narrower than C: the sum runs in C's type.
        # C narrower than an operand: the sum should be wide and round once.
        # K is long, so a sum kept in Float16 stops growing and misses by far.
        @testset "[$name] mixed dense types ($TA, $TB) -> $TC" for (TA, TB, TC, rtol) in
                ((Float16, Float16, Float32, 1e-5), (Float16, Float32, Float32, 1e-5),
                 (Float32, Float16, Float16, 1e-3), (Float32, Float32, Float16, 1e-3))
            rng = MersenneTwister(5)
            n, k = 24, 6000
            A, B = TA.(rand(rng, Float32, n, k) ./ 8), TB.(rand(rng, Float32, k, n) ./ 8)
            Cd = _to_backend(AT, zeros(TC, n, n))
            NextLA.gemmtr!('L', 'N', 'N', 1, _to_backend(AT, A), _to_backend(AT, B), 0, Cd)
            sync(Cd)
            tri = _gemmtr_tri('L', n)
            gemmtr_ok = _tiled_err(Array(Cd)[tri], (Float64.(A) * Float64.(B))[tri]) < rtol

            R = rand(rng, Float32, 3000, 3000) ./ 8
            S, B = TA.((R + transpose(R)) ./ 2), TB.(rand(rng, Float32, 3000, 4) ./ 8)
            Cd = _to_backend(AT, zeros(TC, 3000, 4))
            # One slice: split-K sums short slices, which hides a narrow sum.
            NextLA.SYMM_KERNEL!('L', 'L', 1, _to_backend(AT, S), _to_backend(AT, B), 0, Cd; split = 1)
            sync(Cd)
            symm_ok = _tiled_err(Array(Cd), Float64.(S) * Float64.(B)) < rtol

            # _needs_wide_accum widens only when all three types are the same.
            narrow = TC == Float16
            @test gemmtr_ok broken = narrow
            @test symm_ok broken = narrow
        end

        # GPU only, as in symm.jl: BFloat16 arithmetic comes with the GPU package.
        if name != "CPU" && isdefined(Core, :BFloat16)
            @testset "[$name] gemmtr! BFloat16" begin
                T = Core.BFloat16
                rng = MersenneTwister(5)
                Ad, Bd, Cd = (T.(_to_backend(AT, rand(rng, Float32, d))) for d in ((40, 300), (300, 40), (40, 40)))
                wide(X) = Float64.(Array(Float32.(X)))
                C0 = wide(Cd)
                ref = wide(Ad) * wide(Bd) + C0
                NextLA.gemmtr!('L', 'N', 'N', T(1f0), Ad, Bd, T(1f0), Cd)
                sync(Cd)
                tri = _gemmtr_tri('L', 40)
                @test _tiled_err(wide(Cd)[tri], ref[tri]) < 1e-2
                @test wide(Cd)[.!tri] == C0[.!tri]
            end
        end
    end
end
