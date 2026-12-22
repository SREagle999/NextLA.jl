# GPU half of gemmtr_check.jl, included from it on a node where CUDA works.
println("GPU: ", CUDA.name(CUDA.device()))
n0 = passed[]
tocu(x) = CuArray(x)
for (label, f) in variants(), T in (Float32, Float64, ComplexF32), uplo in ('L', 'U'), (ta, tb) in TRANS
    for (n, k) in ((37, 150), (300, 17), (700, 33), (1000, 1000), (2100, 256))
        check(tocu, label, f, T, uplo, ta, tb, n, k)
    end
end
for uplo in ('L', 'U')
    check(tocu, "gemmtr!", NextLA.gemmtr!, Float32, uplo, 'N', 'T', 700, 300; beta0 = true)
    check(tocu, "gemmtr!", NextLA.gemmtr!, Float16, uplo, 'T', 'N', 700, 256)
end
println("  passed ", passed[] - n0)
