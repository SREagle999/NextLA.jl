# Compare quick-bench runs of NextLA GEMMTR against a base run.
#
#   julia bench/gemmtr_compare.jl bench/results/gemmtr_quick/NN_base bench/results/gemmtr_quick/MM_change [...]
#
# For each case (trans, n, k) the score is NextLA gemmtr! GFLOP/s (triangle
# flops, n(n+1)k) over cuBLAS GEMM GFLOP/s (full C, 2n²k) of the same run, which
# cancels most of the difference between GPU nodes and clocks; 100% is GEMM's
# rate, about half its time. SYRKX, where the run has it, is shown the same way.
# Prints each run's score per case, its ratio to the base, and the geometric
# mean of those ratios; flags failed error checks.

const NEXTLA = "NextLA gemmtr!"

function load(dir)
    lines = readlines(joinpath(dir, "data.csv"))
    hdr = split(lines[1], ',')
    col(name) = findfirst(==(name), hdr)
    g = Dict{Tuple{String,String,Int,Int},Float64}()
    err = Dict{Tuple{String,Int,Int},Float64}()
    for l in lines[2:end]
        isempty(l) && continue
        r = split(l, ',')
        key = (String(r[col("trans")]), parse(Int, r[col("n")]), parse(Int, r[col("k")]))
        rt = String(r[col("routine")])
        g[(rt, key...)] = parse(Float64, r[col("gflops")])
        rt == NEXTLA && (err[key] = parse(Float64, r[col("rel_err")]))
    end
    score(rt, k) = haskey(g, (rt, k...)) ? g[(rt, k...)] / g[("cuBLAS GEMM", k...)] : NaN
    return Dict(k => (score(NEXTLA, k), score("cuBLAS SYRKX", k), err[k]) for k in keys(err)
                if haskey(g, ("cuBLAS GEMM", k...)))
end

dirs = ARGS
base = load(dirs[1])
keys_ = sort!(collect(keys(base)); by = k -> (k[3] == k[2], k[1], k[2]))
shape(k) = k[3] == k[2] ? "square" : "k=$(k[3])"
name(d) = basename(rstrip(d, '/'))
pct(x) = isnan(x) ? "–" : "$(round(Int, 100x))%"

print(rpad("case", 20), rpad("SYRKX", 8), rpad(name(dirs[1]), 22))
foreach(d -> print(rpad(name(d), 28)), dirs[2:end]); println()
runs = [load(d) for d in dirs[2:end]]
logs = [Float64[] for _ in runs]
for k in keys_
    print(rpad("$(k[1]) n=$(k[2]) $(shape(k))", 20), rpad(pct(base[k][2]), 8),
          rpad("$(pct(base[k][1])) of GEMM", 22))
    for (ri, run) in enumerate(runs)
        if haskey(run, k)
            s, _, e = run[k]
            ratio = s / base[k][1]
            push!(logs[ri], log(ratio))
            flag = e < sqrt(eps(Float32)) ? "" : " WRONG"
            print(rpad("$(pct(s))  x$(round(ratio; digits = 2))$flag", 28))
        else
            print(rpad("–", 28))
        end
    end
    println()
end
print(rpad("geomean", 50))
for l in logs
    print(rpad(isempty(l) ? "–" : "x$(round(exp(sum(l) / length(l)); digits = 3))  min x$(round(exp(minimum(l)); digits = 2))", 28))
end
println()
