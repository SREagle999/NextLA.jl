# Accuracy of FP32 symm!/gemmtr! and cuBLAS GEMM against an FP64 reference.
#
#   OPN=symm julia --project=bench bench/accuracy_check.jl      (GPU node; or OPN=gemmtr)
#
# Exits 1 on a relative error of 1e-5 or more, or a write outside gemmtr!'s triangle.
# ACC_CSV names the output file (bench/results/accuracy_<OPN>.csv).
# Signed (normal) data, seeds 1-3, alpha = 1.5, beta = -0.5. Large n: 256 random
# columns of the product are checked instead of all.
using NextLA, CUDA, LinearAlgebra, Random
const CB = CUDA.CUBLAS
fro(X) = sqrt(sum(abs2, X))
rel(X, Y) = Float64(fro(X .- Y) / fro(Y))
op(X, t) = t == 'N' ? X : permutedims(X)
CUDA.functional() || error("no GPU")
CUDA.seed!(1); a = Array(CUDA.rand(Float32, 100)); CUDA.seed!(1); b = Array(CUDA.rand(Float32, 100)); CUDA.seed!(2); c = Array(CUDA.rand(Float32, 100))
a == b && a != c || error("CUDA.seed! does not control CUDA.rand")
const SYMM = ENV["OPN"] == "symm"
const α, β = 1.5f0, -0.5f0
const OUTCSV = get(ENV, "ACC_CSV", joinpath(@__DIR__, "results", "accuracy_$(ENV["OPN"]).csv"))
mkpath(dirname(OUTCSV))
fails = String[]
io = open(OUTCSV, "w"); println(io, "seed,variant,uplo,n,k,cols,err_nextla,err_cublas_gemm,untouched_ok")
shapes = [(256, 256), (512, 512), (777, 777), (1000, 256), (1024, 1024), (2048, 256), (2048, 2048), (3001, 300), (4096, 4096), (8192, 256), (8192, 8192), (16384, 256), (32768, 256), (16384, 16384), (32768, 32768)]
for seed in 1:3, (n, k) in shapes
    seed > 1 && n == k && n > 8192 && continue
    variants = SYMM ? ["L", "R"] : ["NN", "NT", "TN"]
    n == 32768 == k && (variants = variants[1:1])
    for (vi, v) in enumerate(variants), uplo in ('L', 'U')
        n >= 16384 && uplo == 'U' && vi > 1 && continue
        GC.gc(); CUDA.reclaim(); CUDA.seed!(100seed + vi)
        cols = n == k && n < 4096 || n <= 1024 ? collect(1:(SYMM && v == "R" ? n : (SYMM ? k : n))) :
               sort(randperm(MersenneTwister(seed), SYMM && v == "L" ? k : n)[1:256])
        if SYMM
            R = CUDA.randn(Float32, n, n); X = R .+ transpose(R); CUDA.unsafe_free!(R)
            Y = v == "L" ? CUDA.randn(Float32, n, k) : CUDA.randn(Float32, k, n)
            L, Rr, ta, tb = v == "L" ? (X, Y, 'N', 'N') : (Y, X, 'N', 'N')
        else
            ta, tb = v[1], v[2]
            L = ta == 'N' ? CUDA.randn(Float32, n, k) : CUDA.randn(Float32, k, n)
            Rr = tb == 'N' ? CUDA.randn(Float32, k, n) : CUDA.randn(Float32, n, k)
        end
        m = ta == 'N' ? size(L, 1) : size(L, 2); nc = tb == 'N' ? size(Rr, 2) : size(Rr, 1)
        C0 = CUDA.randn(Float32, m, nc); J = CuArray(cols)
        sub = Float64.(tb == 'N' ? Rr[:, J] : permutedims(Rr[J, :]))
        L64 = Float64.(L); ref = Float64.(C0[:, J])
        CB.gemm!(ta, 'N', 1.5, L64, sub, -0.5, ref); CUDA.unsafe_free!(L64)
        mask = SYMM ? nothing : (uplo == 'L' ? ((1:m) .>= J') : ((1:m) .<= J'))
        pick(M) = mask === nothing ? M : ifelse.(mask, M, 0.0)
        C = copy(C0); CB.gemm!(ta, tb, α, L, Rr, β, C); eg = rel(pick(Float64.(C[:, J])), pick(ref))
        copyto!(C, C0); ok = true
        if SYMM
            # poison the triangle that must not be read
            X .= uplo == 'L' ? ifelse.((1:n) .>= (1:n)', X, NaN32) : ifelse.((1:n) .<= (1:n)', X, NaN32)
            NextLA.symm!(v[1], uplo, α, X, Y, β, C)
        else
            NextLA.gemmtr!(uplo, ta, tb, α, L, Rr, β, C)
            ok = uplo == 'L' ? all(((1:n) .>= (1:n)') .| (C .== C0)) : all(((1:n) .<= (1:n)') .| (C .== C0))
        end
        en = rel(pick(Float64.(C[:, J])), pick(ref))
        en < 1e-5 && ok || push!(fails, "seed=$seed $v $uplo n=$n k=$k err=$en untouched=$ok")
        println(io, join((seed, v, uplo, n, k, length(cols), en, eg, ok), ',')); flush(io)
        foreach(CUDA.unsafe_free!, (L, Rr, C, C0, ref, sub))
    end
end
close(io)
foreach(f -> println("FAILED ", f), fails)
println(isempty(fails) ? "ALL PASSED" : "$(length(fails)) FAILED")
isempty(fails) || exit(1)
