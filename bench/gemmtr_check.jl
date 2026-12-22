# Correctness of GEMMTR across its kernels and tiling choices. Run before timing
# a change to the kernel (gemmtr_tune.sbatch does): any failure exits 1.
#
#   julia --project=bench bench/gemmtr_check.jl                (GPU node: CPU and GPU)
#   GEMMTR_CHECK_CPU=1 julia --project=. bench/gemmtr_check.jl  (log-in node: CPU only)
#
# Do not load CUDA on a log-in node: CUDA.jl precompiled there, with no driver,
# finds no CUDA runtime afterwards on the GPU nodes that share ~/.julia.
#
# CPU: every element type, uplo and trans pair, through gemmtr!, the naive kernel
# and the tiled one at regs = 2/4/8 and split = 1/3/7, on sizes that do not fit
# the tiles. GPU, when CUDA works: the PTX of the FP32 kernels (local-memory loads,
# spills, calls, ptxas registers), then the default plan on sizes up to 2100 and
# forced regs/split.
# Each check: random C, the triangle against a dense multiply, and the other
# triangle bit-for-bit unchanged; beta = 0 runs with NaN in the triangle.
using NextLA, LinearAlgebra, Random
const CPU_ONLY = get(ENV, "GEMMTR_CHECK_CPU", "") == "1"
CPU_ONLY || using CUDA

const RNG = MersenneTwister(3)
fails = String[]
passed = Ref(0)

hostop(X, t) = t == 'N' ? X : t == 'T' ? transpose(X) : adjoint(X)

# f(uplo, ta, tb, alpha, A, B, beta, C); label names it in a failure.
function check(to, label, f, T, uplo, ta, tb, n, k; beta0 = false)
    A = ta == 'N' ? rand(RNG, T, n, k) : rand(RNG, T, k, n)
    B = tb == 'N' ? rand(RNG, T, k, n) : rand(RNG, T, n, k)
    C = rand(RNG, T, n, n)
    tri = [uplo == 'L' ? i >= j : i <= j for i in 1:n, j in 1:n]
    beta0 && (C[tri] .= T(NaN))
    α, β = T(1.5), beta0 ? zero(T) : T(0.5)
    W = T == Float16 ? Float32 : T
    Cw = beta0 ? zeros(W, n, n) : W.(C)
    ref = W(α) * hostop(W.(A), ta) * hostop(W.(B), tb) + W(β) * Cw
    Cd = to(C)
    f(uplo, ta, tb, α, to(A), to(B), β, Cd)
    Ch = Array(Cd)
    e = norm(W.(Ch[tri]) - ref[tri]) / norm(ref[tri])
    if e < sqrt(eps(real(T))) && Ch[.!tri] == C[.!tri]
        passed[] += 1
    else
        push!(fails, "$(to) $label $T uplo=$uplo trans=$ta$tb n=$n k=$k beta0=$beta0 err=$e " *
                     "other triangle $(Ch[.!tri] == C[.!tri] ? "kept" : "WRITTEN")")
    end
end

# (label, f) of every way to run GEMMTR worth checking: the default plan, the
# naive kernel, and the tiled one with regs and split forced (split 7 leaves
# fewer tiles than slices on the small sizes).
kernel(; kw...) = (a...) -> NextLA.GEMMTR_KERNEL!(a...; kw...)
variants() = Any[("gemmtr!", NextLA.gemmtr!), ("naive", NextLA.GEMMTR_NAIVE!),
                 (("regs=$R split=$P", kernel(regs = R, split = P)) for R in (2, 4, 8) for P in (1, 3, 7))...]
skip(label, T) = startswith(label, "regs=8") && sizeof(T) > 8

const SIZES = ((37, 150), (129, 64), (300, 17))
const TRANS = [(a, b) for a in ('N', 'T', 'C') for b in ('N', 'T', 'C')]

println("CPU")
for (label, f) in variants(), T in (Float32, Float64, ComplexF32, ComplexF64),
    uplo in ('L', 'U'), (ta, tb) in TRANS, (n, k) in SIZES
    skip(label, T) && continue
    check(identity, label, f, T, uplo, ta, tb, n, k)
end
for uplo in ('L', 'U')
    check(identity, "gemmtr!", NextLA.gemmtr!, Float32, uplo, 'N', 'T', 200, 70; beta0 = true)
    check(identity, "gemmtr!", NextLA.gemmtr!, Float16, uplo, 'T', 'N', 100, 90)
end
println("  passed ", passed[], ", failed ", length(fails))

if !CPU_ONLY && CUDA.functional()
    include(joinpath(@__DIR__, "gemmtr_check_gpu.jl"))
end

if isempty(fails)
    println("ALL PASSED (", passed[], ")")
else
    println("FAILED ", length(fails), ":")
    foreach(f -> println("  ", f), first(fails, 20))
    exit(1)
end
