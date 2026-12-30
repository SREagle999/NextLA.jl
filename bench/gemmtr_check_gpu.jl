# GPU half of gemmtr_check.jl, included from it on a node where CUDA works. Kept
# apart because CUDA.@device_code_ptx needs CUDA loaded to be even parsed.
println("GPU: ", CUDA.name(CUDA.device()))
# First, before any check compiles these kernels: @device_code_ptx sees only
# what it compiles. The FP32 tiled kernel per regs and trans pair.
for R in (2, 4, 8), (ta, tb) in (('N', 'N'), ('N', 'T'), ('T', 'N'))
    CUDA.seed!(1)
    A = CUDA.rand(Float32, 512, 512); B = CUDA.rand(Float32, 512, 512); C = CUDA.rand(Float32, 512, 512)
    io = IOBuffer()
    CUDA.@device_code_ptx io = io NextLA.GEMMTR_KERNEL!('L', ta, tb, 1f0, A, B, 0f0, C; regs = R, split = 1)
    ptx = String(take!(io))
    cnt(pat) = count(pat, ptx)
    println("  PTX regs=$R trans=$ta$tb: ld.shared.f32 ", cnt(r"ld\.shared\.f32"),
            "  ld.shared.v4.f32 ", cnt(r"ld\.shared\.v4\.f32"),
            "  st.shared ", cnt(r"st\.shared"), "  fma.rn.f32 ", cnt(r"fma\.rn\.f32"),
            "  ld/st.local (spills) ", cnt(r"ld\.local"), "/", cnt(r"st\.local"))
    # Device functions left as calls (not inlined): their arguments go through
    # local memory.
    calls = unique(m.captures[1] for m in eachmatch(r"\.func\s+(?:\([^)]*\)\s*)?(\w+)\(", ptx))
    isempty(calls) || println("      calls: ", join(calls, ", "))
    # Registers and spills from ptxas, at the register cap the launch uses.
    try
        jll = only(filter(m -> nameof(m) == :CUDA_Compiler_jll, Base.loaded_modules_array()))
        cap = CUDA.capability(CUDA.device())
        f = tempname() * ".ptx"
        write(f, ptx)
        mr = NextLA._tile_maxregs(Float32, R)
        capflag = mr === nothing ? String[] : ["--maxrregcount=$mr"]
        # ptxas -v reports on stderr: capture both streams, not Julia's stdout.
        buf = IOBuffer()
        run(pipeline(`$(jll.ptxas()) -arch=sm_$(cap.major)$(cap.minor) -c -v $capflag $f -o /dev/null`;
                     stdout = buf, stderr = buf))
        rm(f; force = true)
        for l in split(String(take!(buf)), '\n')
            m = match(r"(Used \d+ registers|\d+ bytes stack frame, \d+ bytes spill stores, \d+ bytes spill loads)", l)
            m === nothing || println("      ptxas$(isempty(capflag) ? "" : " " * capflag[1]): ", m.captures[1])
        end
    catch e
        println("      ptxas: unavailable (", sprint(showerror, e)[1:min(end, 80)], ")")
    end
end

n0 = passed[]
tocu(x) = CuArray(x)
for T in (Float32, Float64, ComplexF32), uplo in ('L', 'U'), (ta, tb) in TRANS
    for (n, k) in ((37, 150), (300, 17), (700, 33), (1000, 1000), (2100, 256))
        check(tocu, "gemmtr!", NextLA.gemmtr!, T, uplo, ta, tb, n, k)    # default plan
    end
    for (label, f) in variants()[2:end]
        skip(label, T) && continue
        check(tocu, label, f, T, uplo, ta, tb, 300, 129)
    end
end
for uplo in ('L', 'U')
    check(tocu, "gemmtr!", NextLA.gemmtr!, Float32, uplo, 'N', 'T', 700, 300; beta0 = true)
    check(tocu, "gemmtr!", NextLA.gemmtr!, Float16, uplo, 'T', 'N', 700, 256)
end
println("  passed ", passed[] - n0)
