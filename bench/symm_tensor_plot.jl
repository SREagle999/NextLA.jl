# Figure from a symm_tensor.jl CSV, in the style of symm_plot.jl: runtime ratio
# cuBLAS GEMM FP16 / NextLA symm! (×100%), one panel per (side, storage of A).
# Dark bars: symm! on tensor cores; pale bars: the scalar kernel. Writes an SVG; no packages.
#
#   julia bench/symm_tensor_plot.jl bench/results/symm_tensor_<time>.csv [out.svg] [gpu label]

const CSVFILE = ARGS[1]
const OUT     = length(ARGS) >= 2 ? ARGS[2] : replace(CSVFILE, r"\.csv$" => ".svg")
const GPU     = length(ARGS) >= 3 ? ARGS[3] : "NVIDIA"
const SERIES  = (("NextLA symm! scalar", "scalar kernel", "#c8e39b"),
                 ("NextLA symm! tensor", "tensor cores", "#76b900"))
const TOL     = 1e-3        # as symm_tensor.jl

lines = readlines(CSVFILE)
hdr = split(lines[1], ',')
rows = [Dict(zip(hdr, split(l, ','))) for l in lines[2:end] if !isempty(l)]
filter!(r -> r["k"] == r["n"], rows)
isempty(rows) && error("no rows with square B in $CSVFILE")
data = Dict((r["side"], r["storage"], parse(Int, r["n"]), r["routine"]) =>
            (parse(Float64, r["pct_of_cublas_fp16"]), parse(Float64, r["rel_err"])) for r in rows)
sides    = unique(r["side"] for r in rows)
storages = unique(r["storage"] for r in rows)
sizes    = sort!(unique(parse(Int, r["n"]) for r in rows))

function heading(storage)
    storage == "dense" && return ("A dense, FP16", "NextLA's kernel does all the work")
    levels = count(==('/'), storage)
    return ("A mixed-precision tree, $levels level$(levels > 1 ? "s" : "")",
            "all blocks FP16; off-diagonal ones go to cuBLAS")
end

# Layout
W_ROWLBL, W_PANEL, H_PANEL, H_TOP, H_COLHDR, H_LEG = 150, 440, 260, 80, 50, 60
W = W_ROWLBL + length(storages) * W_PANEL
H = H_TOP + H_COLHDR + length(sides) * H_PANEL + H_LEG
io = IOBuffer()
p(s...) = println(io, s...)
txt(x, y, s; size=14, anchor="middle", weight="normal", style="normal", fill="#222") =
    p("""<text x="$x" y="$y" font-size="$size" text-anchor="$anchor" font-weight="$weight" font-style="$style" fill="$fill">$s</text>""")
line(x1, y1, x2, y2; stroke="#999", dash="none") =
    p("""<line x1="$x1" y1="$y1" x2="$x2" y2="$y2" stroke="$stroke" stroke-dasharray="$dash"/>""")

p("""<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" viewBox="0 0 $W $H" font-family="Helvetica, Arial, sans-serif">""")
p("""<rect width="100%" height="100%" fill="white"/>""")
txt(W / 2, 32, "Runtime Ratio: cuBLAS GEMM vs. Julia SYMM Implementation (FP16, FP32 accum.)"; size=20, weight="bold")
txt(W / 2, 56, "(Higher Values Indicate Better Julia Performance; cuBLAS uses tensor cores)"; size=15, style="italic")

for (ci, storage) in enumerate(storages)
    left = W_ROWLBL + (ci - 1) * W_PANEL
    title, note = heading(storage)
    txt(left + W_PANEL / 2, H_TOP + 26, title; size=17, fill="#444")
    txt(left + W_PANEL / 2, H_TOP + 43, note; size=11, fill="#777")
    ci > 1 && line(left, H_TOP, left, H - H_LEG; stroke="#bbb")
end
line(W_ROWLBL - 10, H_TOP, W_ROWLBL - 10, H - H_LEG; stroke="#bbb")

for (ri, side) in enumerate(sides)
    top = H_TOP + H_COLHDR + (ri - 1) * H_PANEL
    line(20, top, W - 20, top; dash="4,4", stroke="#bbb")
    txt(W_ROWLBL / 2 - 5, top + H_PANEL / 2, "SYMM"; size=20)
    txt(W_ROWLBL / 2 - 5, top + H_PANEL / 2 + 22, "side = $side"; fill="#555")
    for (ci, storage) in enumerate(storages)
        left = W_ROWLBL + (ci - 1) * W_PANEL
        px0, px1 = left + 60, left + W_PANEL - 20
        py0, py1 = top + 30, top + H_PANEL - 45
        ymax = max(100, maximum(first(v) for ((_, _, _, routine), v) in data if startswith(routine, "NextLA")))
        ypos(v) = py1 - (py1 - py0) * v / ymax
        for t in 0:25:ymax
            txt(px0 - 8, ypos(t) + 4, string(Int(t)); size=11, anchor="end", fill="#555")
        end
        ci == 1 && ri == 1 && txt(px0 - 40, py0 - 12, "Runtime Ratio (%)"; size=11, anchor="start", fill="#333")
        line(px0, py1, px1, py1; stroke="#666")
        line(px0, ypos(100), px1, ypos(100); dash="8,5", stroke="#888")
        slot = (px1 - px0) / length(sizes)
        bw = 0.36slot
        for (i, n) in enumerate(sizes)
            cx = px0 + (i - 0.5) * slot
            for (s, (routine, name, color)) in enumerate(SERIES)
                haskey(data, (side, storage, n, routine)) || continue
                v, err = data[(side, storage, n, routine)]
                ok = err < TOL
                x = cx + (s - 2) * bw
                p("""<rect x="$x" y="$(ypos(v))" width="$(bw - 1)" height="$(py1 - ypos(v))" fill="$(ok ? color : "#bbbbbb")"><title>$name, n=$n: $(round(v; digits=1))%  (rel err $(round(err; sigdigits=2)))</title></rect>""")
                txt(x + bw / 2, ypos(v) - 4, v < 1 ? "&lt;1" : string(round(Int, v)); size=10, fill="#444")
                ok || txt(x + bw / 2, ypos(v) - 16, "wrong"; size=10, fill="#c00")
            end
            txt(cx, py1 + 16, string(n); size=12, fill="#333")
        end
        ri == length(sides) && txt((px0 + px1) / 2, py1 + 36, "Matrix Size (n×n)"; size=12, fill="#333")
    end
end

ly = H - H_LEG / 2 + 5
for (x, (_, name, color)) in zip((W / 2 - 190, W / 2 + 40), reverse(SERIES))
    p("""<rect x="$x" y="$(ly - 13)" width="16" height="16" fill="$color"/>""")
    txt(x + 24, ly, "$GPU, $name"; size=15, anchor="start", weight="bold")
end
p("</svg>")

write(OUT, take!(io))
println("Saved ", OUT)
