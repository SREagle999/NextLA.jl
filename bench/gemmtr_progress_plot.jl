# Figure of GEMMTR tuning progress: NextLA gemmtr! as a share of cuBLAS GEMM of
# the same run (GFLOP/s of the triangle's n(n+1)k flops over GEMM's 2n²k; higher
# is better, 100% = GEMM's rate, about half its time), one bar per quick-bench
# run for each case, k = 256 and square in two panels. A grey tick marks cuBLAS
# SYRKX of the last run (NT and TN only: SYRKX has no NN). Writes an SVG; no
# packages. Bars carry a hover tooltip; the last run's bars are labelled.
#
#   julia bench/gemmtr_progress_plot.jl out.svg "label=bench/results/gemmtr_quick/NN_x" ... [--gpu "NVIDIA L40S"]
#
# Runs are drawn in the order given, light to dark (an ordinal blue ramp).

args = copy(ARGS)
gpu = "NVIDIA"
if (g = findfirst(==("--gpu"), args)) !== nothing
    gpu = args[g + 1]
    deleteat!(args, g:(g + 1))
end
out = args[1]
runs = [(String(first(split(a, '=', limit = 2))), String(last(split(a, '=', limit = 2)))) for a in args[2:end]]
length(runs) <= 5 || error("at most 5 runs: the ramp has 5 steps")

# (trans, n, k) => (% of GEMM, NextLA GFLOP/s, GEMM GFLOP/s, SYRKX % or NaN)
function load(dir)
    lines = readlines(joinpath(dir, "data.csv"))
    hdr = split(lines[1], ',')
    col(name) = findfirst(==(name), hdr)
    g = Dict{Tuple{String,String,Int,Int},Float64}()
    for l in lines[2:end]
        isempty(l) && continue
        r = split(l, ',')
        g[(String(r[col("routine")]), String(r[col("trans")]), parse(Int, r[col("n")]), parse(Int, r[col("k")]))] =
            parse(Float64, r[col("gflops")])
    end
    out = Dict{Tuple{String,Int,Int},NTuple{4,Float64}}()
    for ((rt, key...), v) in g
        rt == "NextLA gemmtr!" || continue
        gm = get(g, ("cuBLAS GEMM", key...), NaN)
        sy = get(g, ("cuBLAS SYRKX", key...), NaN)
        out[key] = (100v / gm, v, gm, 100sy / gm)
    end
    return out
end
data = [load(d) for (_, d) in runs]

# Ordinal blue ramp (steps 250, 350, 450, 550, 700 of the reference palette):
# the lightest clears 2:1 on white, neighbours >= 8 apart in OKLab.
# Fewer runs take steps spread over the ramp, lightest and darkest kept.
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"][
    [[5], [1, 5], [1, 3, 5], [1, 2, 4, 5], [1, 2, 3, 4, 5]][length(runs)]]
INK, INK2, GRID, SURF = "#191919", "#666666", "#e3e3e3", "#ffffff"

allkeys = union((keys(d) for d in data)...)
sizes = sort!(unique(k[2] for k in allkeys))
transes = [t for t in ("NT", "TN", "NN") if any(k -> k[1] == t, allkeys)]
rectk = only(unique(k[3] for k in allkeys if k[3] != k[2]))
panels = [("k = $rectk", false), ("square, k = n", true)]
kof(t, n, square) = square ? (t, n, n) : (t, n, rectk)

vmax = maximum(max(v[1], isnan(v[4]) ? 0.0 : v[4]) for d in data for v in values(d))
ymax = max(110, 20 * cld(round(Int, vmax) + 8, 20))
W_PANEL, H_PLOT, TOP, LEFT, BOTTOM = 620, 300, 96, 64, 92
W = LEFT + 2 * W_PANEL + 24
H = TOP + H_PLOT + BOTTOM
io = IOBuffer()
p(s...) = println(io, s...)
esc(s) = replace(s, "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
txt(x, y, s; size = 12, anchor = "middle", weight = "normal", fill = INK) =
    p("""<text x="$x" y="$y" font-size="$size" text-anchor="$anchor" font-weight="$weight" fill="$fill">$(esc(s))</text>""")

p("""<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" viewBox="0 0 $W $H" font-family="Helvetica, Arial, sans-serif">""")
p("""<rect width="100%" height="100%" fill="$SURF"/>""")
txt(LEFT, 28, "NextLA GEMMTR as a share of cuBLAS GEMM speed, FP32, $gpu"; size = 18, weight = "bold", anchor = "start")
txt(LEFT, 48, "GFLOP/s on the triangle over cuBLAS GEMM's on the full C, same run; higher is better, 100% = GEMM's rate (about half its time)";
    size = 13, fill = INK2, anchor = "start")

# Legend, one row under the title
lx = LEFT
for (ri, (label, _)) in enumerate(runs)
    p("""<rect x="$lx" y="62" width="12" height="12" rx="2" fill="$(RAMP[ri])"/>""")
    txt(lx + 18, 72, label; anchor = "start", fill = INK)
    global lx += 34 + 7.6 * length(label)
end
p("""<line x1="$lx" y1="68" x2="$(lx + 16)" y2="68" stroke="$INK2" stroke-width="2" stroke-dasharray="3,2"/>""")
txt(lx + 22, 72, "cuBLAS SYRKX ($(runs[end][1]) run)"; anchor = "start", fill = INK)

ypos(v) = TOP + H_PLOT - H_PLOT * min(v, ymax) / ymax
groups = [(t, n) for t in transes for n in sizes]
for (pi, (ptitle, square)) in enumerate(panels)
    x0 = LEFT + (pi - 1) * W_PANEL
    px0, px1 = x0 + 8, x0 + W_PANEL - 16
    txt((px0 + px1) / 2, TOP - 6, ptitle; size = 13, weight = "bold")
    for t in 0:20:ymax
        p("""<line x1="$px0" y1="$(ypos(t))" x2="$px1" y2="$(ypos(t))" stroke="$GRID" stroke-width="1"/>""")
        pi == 1 && txt(px0 - 8, ypos(t) + 4, "$t%"; size = 11, anchor = "end", fill = INK2)
    end
    slot = (px1 - px0) / length(groups)
    nb = length(runs)
    bw = min(14, (0.8slot - 2 * (nb - 1)) / nb)
    for (gi, (t, n)) in enumerate(groups)
        cx = px0 + (gi - 0.5) * slot
        key = kof(t, n, square)
        gw = nb * bw + 2 * (nb - 1)
        for ri in 1:nb
            haskey(data[ri], key) || continue
            v, gnl, ggm, _ = data[ri][key]
            x = cx - gw / 2 + (ri - 1) * (bw + 2)
            y, yb = ypos(v), ypos(0)
            r = min(4, bw / 2, yb - y)
            # bar rounded at its data end only, anchored to the baseline
            p("""<path d="M$x,$yb V$(y + r) Q$x,$y $(x + r),$y H$(x + bw - r) Q$(x + bw),$y $(x + bw),$(y + r) V$yb Z" fill="$(RAMP[ri])"><title>$(runs[ri][1]) — $t, n=$n, k=$(key[3]): $(round(Int, v))% of cuBLAS GEMM ($(round(Int, gnl)) vs $(round(Int, ggm)) GFLOP/s)</title></path>""")
            ri == nb && txt(x + bw / 2, y - 4, "$(round(Int, v))"; size = 10, fill = INK)
        end
        if haskey(data[end], key) && !isnan(data[end][key][4])
            s = data[end][key][4]
            p("""<line x1="$(cx - gw / 2 - 3)" y1="$(ypos(s))" x2="$(cx + gw / 2 + 3)" y2="$(ypos(s))" stroke="$INK2" stroke-width="2" stroke-dasharray="3,2"><title>cuBLAS SYRKX — $t, n=$n, k=$(key[3]): $(round(Int, s))% of cuBLAS GEMM</title></line>""")
        end
        txt(cx, ypos(0) + 16, n >= 1024 ? "$(n ÷ 1024)k" : string(n); size = 11, fill = INK)
        n == sizes[1] && txt(px0 + (gi - 1 + length(sizes) / 2) * slot, ypos(0) + 34, "trans $t"; size = 11, fill = INK2)
        if n == sizes[end] && gi < length(groups)
            xs = px0 + gi * slot
            p("""<line x1="$xs" y1="$(ypos(0) + 4)" x2="$xs" y2="$(ypos(0) + 38)" stroke="$GRID" stroke-width="1"/>""")
        end
    end
    p("""<line x1="$px0" y1="$(ypos(0))" x2="$px1" y2="$(ypos(0))" stroke="$INK2" stroke-width="1"/>""")
    p("""<line x1="$px0" y1="$(ypos(100))" x2="$px1" y2="$(ypos(100))" stroke="$INK" stroke-width="1.5" stroke-dasharray="6,4"/>""")
    pi == 2 && txt(px1, ypos(100) - 5, "cuBLAS GEMM rate"; size = 11, anchor = "end", fill = INK)
end
txt(LEFT + W_PANEL, H - 22, "matrix size n (C is n×n); value labels: last run"; size = 12, fill = INK2)
p("</svg>")
write(out, take!(io))
println("Saved ", out)
