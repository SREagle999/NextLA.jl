# The tiled matmul kernel behind symm! and gemmtr!:
#
#   C (m×n) := alpha * opA(A) * opB(B) + beta * C,  on a region of C,  k inner
#
# The two routines differ in two facts only, each chosen by dispatch:
#
#   form    how an element of an operand is read (_opload): Val('N'), Val('T'),
#           Val('C') as in BLAS, or Val('L'), Val('U') for a symmetric operand
#           stored in that triangle
#   region  which part of C is computed: FullC() or TriangleC{lower}()
#
# KernelAbstractions only: no BLAS or vendor library is called. ptrmm.jl builds
# its own kernel from the register-block helpers here.

# A[r, c] of the full symmetric matrix, read from the stored triangle only.
# The indices are selected, not the load, so work-items do not branch apart.
@inline function _sym_at(A, r, c, lower::Bool)
    stored = lower ? r >= c : r <= c
    return @inbounds A[ifelse(stored, r, c), ifelse(stored, c, r)]
end

# op(X)[r, c]. form is a Val so that each case compiles its own load.
@inline _opload(X, r, c, ::Val{'N'}) = @inbounds X[r, c]
@inline _opload(X, r, c, ::Val{'T'}) = @inbounds X[c, r]
@inline _opload(X, r, c, ::Val{'C'}) = @inbounds conj(X[c, r])
@inline _opload(X, r, c, ::Val{'L'}) = _sym_at(X, r, c, true)
@inline _opload(X, r, c, ::Val{'U'}) = _sym_at(X, r, c, false)

# Whether op(X)'s columns run along X's rows. A symmetric operand reads either way
# round and counts as not transposed.
@inline _transposed(::Val{form}) where {form} = form == 'T' || form == 'C'

# The part of C that is computed. It is tiled by S×S blocks: _nblocks counts
# those with an element in the region, and _in says whether C[I, J] belongs to it.
# _groups is the grid of workgroups for P slices of K, and _block the 1-based (block
# row, block column, slice) of workgroup (gi, gj) in that grid.
struct FullC end
struct TriangleC{lower} end

@inline _in(::FullC, I, J) = true
@inline _in(::TriangleC{lower}, I, J) where {lower} = lower ? I >= J : I <= J

_nblocks(::FullC, m::Int, n::Int, S::Int) = cld(m, S) * cld(n, S)
_nblocks(::TriangleC, m::Int, n::Int, S::Int) = (nb = cld(n, S); nb * (nb + 1) ÷ 2)

# All of C: block rows by block columns, the columns of slice 1, then of slice 2, ...
# Without split no division is needed, which the kernel would repeat per tile.
_groups(::FullC, m::Int, n::Int, S::Int, P::Int) = (cld(m, S), cld(n, S) * P)
@inline function _block(::FullC, gi, gj, n, S, ::Val{split}) where {split}
    split || return (gi, gj, 1)
    nbj = cld(n, S)
    return (gi, (gj - 1) % nbj + 1, (gj - 1) ÷ nbj + 1)
end

# A triangle: its blocks in one dimension, the slices in the other.
_groups(region::TriangleC, m::Int, n::Int, S::Int, P::Int) = (_nblocks(region, m, n, S), P)
# Without split the slice is a constant 1, which the compiler cannot tell from gj.
@inline _block(::TriangleC{lower}, gi, gj, n, S, ::Val{split}) where {lower, split} =
    (_triangle_block(gi, Val(lower))..., split ? gj : 1)

# Block (bi, bj), 1-based, of the g-th block of the lower triangle of blocks, in
# rows: (1,1), (2,1), (2,2), (3,1), ... The upper triangle is its transpose.
# Float32 sqrt, then a step either way to undo its rounding.
@inline function _triangle_block(g, ::Val{lower}) where {lower}
    t = g - 1
    r = unsafe_trunc(Int, (sqrt(Float32(8t + 1)) - 1f0) / 2f0)
    r = (r + 1) * (r + 2) ÷ 2 <= t ? r + 1 : r
    r = r * (r + 1) ÷ 2 > t ? r - 1 : r
    c = t - r * (r + 1) ÷ 2
    return lower ? (r + 1, c + 1) : (c + 1, r + 1)
end

# C := beta*C on the region. beta == 0 overwrites, clearing any NaN.
function _scale!(::FullC, beta, C::AbstractMatrix)
    if iszero(beta)
        fill!(C, zero(eltype(C)))
    elseif !isone(beta)
        C .*= beta
    end
    return C
end

@kernel function triangle_scale_kernel!(C, beta, region)
    I, J = @index(Global, NTuple)
    if _in(region, I, J)
        @inbounds C[I, J] = iszero(beta) ? zero(eltype(C)) : beta * C[I, J]
    end
end

function _scale!(region::TriangleC, beta, C::AbstractMatrix)
    isone(beta) && return C
    backend = KernelAbstractions.get_backend(C)
    triangle_scale_kernel!(backend, (16, 16))(C, eltype(C)(beta), region; ndrange = size(C))
    return C
end

# Work-items per side of a workgroup, and the depth of a tile.
const TILE_WG = 16

# The helpers below are separate functions because a closure inside the kernel
# would capture its reassigned locals, which allocates and does not compile for
# a GPU.
#
# A work-item's running sums, acc, are a tuple: P×Q values stored by columns, only
# ever indexed by constants (ntuple over a Val). That keeps them in registers. A
# @private array, or a tuple indexed by a loop variable, can land in the GPU's
# local memory instead: with arrays, symm! at R = 8 took twice as long on an L40S.

# The rows (columns) of the block that work-item i (j) owns: R of them, in runs of
# `width` adjacent ones, the runs `stride` apart. R = 8: 4(i-1) .+ (1:4) and
# 64 + 4(i-1) .+ (1:4).
# Adjacent values in local memory, at a 16-byte-aligned start, let one 128-bit
# load (ld.shared.v4) fetch four of them; the work-items of a quarter-warp read
# 8 adjacent runs, 128 bytes, without bank conflicts.
@inline function _tile_own(i, ::Val{R}) where {R}
    width = min(R, 4)
    first_row = (i - 1) * width + 1
    stride = TILE_WG * width
    return first_row, stride, width
end

# The a-th of those rows.
@inline function _tile_row(i, a, r::Val)
    first_row, stride, width = _tile_own(i, r)
    return first_row + (a - 1) ÷ width * stride + (a - 1) % width
end

# tile[row:row+3, k], with row - 1 a multiple of 4 and each tile column a multiple
# of 16 bytes long. A backend with a 128-bit local load adds a method for its
# local-memory arrays (ext/cuda/tiled_kernel.jl); LLVM does not merge the four
# loads by itself.
@inline _load_ld4(tile, row, k) = ntuple(q -> (@inbounds tile[row + q - 1, k]), Val(4))

# The R values of tile column k that belong to work-item i. Both tiles are stored
# with the block's rows (tile1) or columns (tile2) down their rows.
@inline function _tile_read(tile, i, k, r::Val{R}) where {R}
    R < 4 && return ntuple(a -> (@inbounds tile[_tile_row(i, a, r), k]), Val(R))
    runs = ntuple(g -> _load_ld4(tile, _tile_row(i, 4g - 3, r), k), Val(R ÷ 4))
    return ntuple(a -> runs[(a - 1) ÷ 4 + 1][(a - 1) % 4 + 1], Val(R))
end

@inline _tile_zeros(::Type{T}, ::Val{PQ}) where {T, PQ} = ntuple(_ -> zero(T), Val(PQ))

# acc + a * transpose(b), with the P×Q acc stored by columns.
@inline _tile_rank1(acc::NTuple{PQ}, a::NTuple{P}, b::NTuple) where {PQ, P} =
    ntuple(q -> (@inbounds muladd(a[(q - 1) % P + 1], b[(q - 1) ÷ P + 1], acc[q])), Val(PQ))

# acc + the sum over the tiles' k of a * transpose(b).
@inline function _tile_block(acc, tile1, tile2, i, j, p::Val, q::Val)
    for k in 1:TILE_WG
        acc = _tile_rank1(acc, _tile_read(tile1, i, k, p), _tile_read(tile2, j, k, q))
    end
    return acc
end

# A tile holds, down its rows, p: the block's rows of opA(A) (tile1) or its
# columns of opB(B) (tile2, `second`), and across, k. So that i, the fastest
# work-item index, walks down a column of the array in memory, i runs along p
# when p is the array's row index, and along k otherwise.
@inline _tile_i_is_p(form::Val, ::Val{second}) where {second} = _transposed(form) == second

# Rows of padding of a tile. With i along p, a warp's two j store a tile column
# apart: S + 16 puts them 16 banks apart, not into one. Otherwise S + 4 makes the
# 16 i fall in 8 banks, not one (the column length at S + 16 is 0 mod 16). Both
# keep the columns 16 bytes long for _load_ld4.
@inline _tile_pad(form::Val, second::Val) = _tile_i_is_p(form, second) ? TILE_WG : 4

# Work-item (i, j)'s share of a tile: R values of p, TILE_WG apart, at one k. P0
# and k0 are the block's and the tile's offsets; past P or K loads as zero.
@inline function _tile_load!(tile, X, form::Val, second::Val{S2}, P0, k0, i, j, P, K,
                             ::Val{R}) where {S2, R}
    x, y = _tile_i_is_p(form, second) ? (i, j) : (j, i)
    k = k0 + y
    for r in 0:(R - 1)
        p = P0 + x + r * TILE_WG
        @inbounds tile[x + r * TILE_WG, y] = (p <= P && k <= K) ?
            eltype(tile)(S2 ? _opload(X, k, p, form) : _opload(X, p, k, form)) :
            zero(eltype(tile))
    end
    return nothing
end

# C[block] := alpha * acc + beta * C[block] on work-item (i, j)'s share of the
# block that starts after row I0 and column J0.
@inline function _tiled_store!(region, C, acc::NTuple{RR}, I0, J0, i, j, m, n, alpha, beta,
                               r::Val{R}) where {RR, R}
    ntuple(Val(RR)) do q
        I = I0 + _tile_row(i, (q - 1) % R + 1, r)
        J = J0 + _tile_row(j, (q - 1) ÷ R + 1, r)
        if I <= m && J <= n && _in(region, I, J)
            v = @inbounds alpha * acc[q]
            # beta == 0 must not read C.
            @inbounds C[I, J] = iszero(beta) ? v : muladd(beta, C[I, J], v)
        end
        nothing
    end
    return nothing
end

# W[I:I+3, J, gk] = v. A backend with a 128-bit global store adds a method
# (ext/cuda/tiled_kernel.jl): W's rows are padded to whole blocks, so I - 1 is a
# multiple of 4 and the four rows exist.
@inline function _store_st4!(W, I, J, gk, v::NTuple{4})
    ntuple(q -> (@inbounds W[I + q - 1, J, gk] = v[q]; nothing), Val(4))
    return nothing
end

# Split-K: the partial sum of one slice of K, unscaled, into W[:, :, gk]. W has
# a row for every row of every block (padded past m), so the runs of 4 adjacent
# rows a work-item owns go out as single stores; only columns past n are skipped.
# The region is applied by tiled_reduce!.
@inline function _tile_store_partial!(W, acc::NTuple{RR}, I0, J0, i, j, n, gk,
                                      r::Val{R}) where {RR, R}
    if R < 4
        ntuple(Val(RR)) do q
            I = I0 + _tile_row(i, (q - 1) % R + 1, r)
            J = J0 + _tile_row(j, (q - 1) ÷ R + 1, r)
            J <= n && (@inbounds W[I, J, gk] = acc[q])
            nothing
        end
    else
        ntuple(Val(RR ÷ 4)) do g                # the g-th run of 4 in acc
            q = 4g - 3
            I = I0 + _tile_row(i, (q - 1) % R + 1, r)
            J = J0 + _tile_row(j, (q - 1) ÷ R + 1, r)
            J <= n && @inbounds _store_st4!(W, I, J, gk, (acc[q], acc[q+1], acc[q+2], acc[q+3]))
            nothing
        end
    end
    return nothing
end

"""
    tiled_kernel!(C, W, A, B, m, n, k, tps, TAcc, alpha, beta, region, formA, formB,
                  Val(R), Val(split))

The tiled matmul behind `symm!` and `gemmtr!`. A workgroup computes an S×S block
of C, S = R*TILE_WG, and each work-item an R×R share of it in registers. Reading
local memory is the bottleneck, and R values from each tile feed R² muladds, so
the reads per muladd fall as 2/R.

The workgroups run over the blocks of the region (`_groups`, `_block`); diagonal
blocks of a triangle are computed whole and stored masked.

The tiles are loaded with work-items TILE_WG apart in the block (`_tile_load!`),
so that neighbouring work-items read neighbouring addresses of A and B. A
symmetric operand is mirrored during the load. For the multiply, work-item i owns
other rows: runs of 4 adjacent ones (`_tile_own`), so that on CUDA one 128-bit load (ld.shared.v4) fetches
four of them (`_load_ld4`): at R = 8, 4 loads per k instead of 16. Split-K partial
sums go out the same way, 4 rows per 128-bit store (`_store_st4!`). Other backends
do the four loads or stores one by one.

With `split` (split-K) they also run over slices of K: the K-tiles are cut into
slices of tps tiles, a workgroup sums over one slice only, and writes its unscaled
partial sum to `W[:, :, slice]`; `tiled_reduce!` then adds the slices into C. That
keeps R large when C has too few blocks to fill the device (C tall and narrow, K
long).

Indices are recomputed after each @synchronize because plain locals do not
survive one on the CPU backend.
"""
@kernel function tiled_kernel!(
    C, W, @Const(A), @Const(B), m::Int, n::Int, k::Int, tps::Int, ::Type{TAcc}, alpha, beta,
    region, formA::Val, formB::Val, ::Val{R}, ::Val{split}
) where {TAcc, R, split}

    gi, gj = @index(Group, NTuple)
    i, j = @index(Local, NTuple)

    tile1 = @localmem TAcc (R * TILE_WG + _tile_pad(formA, Val(false)), TILE_WG)
    tile2 = @localmem TAcc (R * TILE_WG + _tile_pad(formB, Val(true)), TILE_WG)

    acc = @private NTuple{R * R, TAcc} 1
    @inbounds acc[1] = _tile_zeros(TAcc, Val(R * R))

    # Every workgroup runs tps iterations: the bounds of a loop holding a
    # @synchronize must not depend on the group on the CPU backend. Tiles past k
    # (in the last slice) load as zeros.
    for tt in 0:(tps - 1)
        bi, bj, gk = _block(region, gi, gj, n, R * TILE_WG, Val(split))
        k0 = ((gk - 1) * tps + tt) * TILE_WG
        _tile_load!(tile1, A, formA, Val(false), (bi - 1) * R * TILE_WG, k0, i, j, m, k, Val(R))
        _tile_load!(tile2, B, formB, Val(true), (bj - 1) * R * TILE_WG, k0, i, j, n, k, Val(R))

        @synchronize

        @inbounds acc[1] = _tile_block(acc[1], tile1, tile2, i, j, Val(R), Val(R))

        @synchronize
    end

    bi, bj, gk = _block(region, gi, gj, n, R * TILE_WG, Val(split))
    I0 = (bi - 1) * R * TILE_WG
    J0 = (bj - 1) * R * TILE_WG
    if split
        # @inline at the call: without it the store stays a call, and the
        # R² accumulators go to it through local memory.
        @inbounds @inline _tile_store_partial!(W, acc[1], I0, J0, i, j, n, gk, Val(R))
    else
        @inbounds @inline _tiled_store!(region, C, acc[1], I0, J0, i, j, m, n, alpha, beta, Val(R))
    end
end

# C := alpha * sum(W, dims = 3) + beta * C on the region, for split-K. beta == 0
# does not read C.
@kernel function tiled_reduce!(C, @Const(W), P::Int, alpha, beta, region)
    I, J = @index(Global, NTuple)
    if _in(region, I, J)
        s = @inbounds W[I, J, 1]
        for p in 2:P
            s += @inbounds W[I, J, p]
        end
        v = alpha * s
        @inbounds C[I, J] = iszero(beta) ? v : muladd(beta, C[I, J], v)
    end
end

# Workgroups below which a GPU runs short of work and a smaller R is faster.
const TILED_MIN_GROUPS = 256

# A slice of split-K has at least this many K-tiles. For a full C, 8 keeps loading
# the first tile and writing the partial sum small next to the slice's work.
_min_slice_tiles(::FullC) = 8
# A triangle has half the workgroups, and at 8 the plan split K at n = 1024-2048
# where that only added the workspace's traffic (quick run 03: x0.79). From the
# sweep of every (regs, split) (run 06, L40S FP32): at k = 256 no split is best;
# at 1024² (4, 2), at 2048² (8, 2), at n = 512, k = 4096 (8, 16) or (4, 8). 32
# tiles (k = 512 a slice) picks within 11% of the best swept in each case.
_min_slice_tiles(::TriangleC) = 32

# Slices of K for blocks of side R*TILE_WG: enough to make TILED_MIN_GROUPS
# workgroups, no more than K has room for. 1 means no split.
function _tiled_split(region, m::Int, n::Int, k::Int, R::Int)
    groups = _nblocks(region, m, n, R * TILE_WG)
    groups >= TILED_MIN_GROUPS && return 1
    return max(1, min(cld(TILED_MIN_GROUPS, groups), cld(k, TILE_WG) ÷ _min_slice_tiles(region)))
end

# Workgroups, after splitting K, that a GPU needs at the least (about one per SM
# on an L40S). An R that cannot reach them even split gives way to a smaller R.
const TILED_MIN_SPLIT_GROUPS = 128

# (R, slices). On a GPU, the largest R that, with K split as far as _tiled_split
# allows, still makes TILED_MIN_SPLIT_GROUPS workgroups. On an L40S, FP32:
#   full C:    R = 8 from n = 1024, R = 4 split at n = 512, where R = 8 split had
#              too few groups
#   triangle:  at k = 256, R = 2 at n = 512, 4 at 1024, 8 from 2048, none split
# R = 8 needs 64 accumulators per work-item, too many registers for elements over
# 4 bytes. The CPU backend takes R = 4 once there are enough blocks, else 2, and
# does not split K.
function _tiled_plan(backend, region, ::Type{T}, m::Int, n::Int, k::Int) where {T}
    backend isa KernelAbstractions.CPU &&
        return (_nblocks(region, m, n, 4 * TILE_WG) >= TILED_MIN_GROUPS ? 4 : 2, 1)
    rmax = sizeof(T) <= 4 ? 8 : 4
    for R in (8, 4)
        R <= rmax || continue
        P = _tiled_split(region, m, n, k, R)
        _nblocks(region, m, n, R * TILE_WG) * P >= TILED_MIN_SPLIT_GROUPS && return (R, P)
    end
    return (2, _tiled_split(region, m, n, k, 2))
end

# Registers per work-item to compile the kernel for, or nothing for the
# compiler's choice. At R = 8, FP32, ptxas takes 156: one workgroup of 256 per
# SM (65536 registers); at 128, two fit. Used where the backend can set it
# (ext/cuda/tiled_kernel.jl).
_tile_maxregs(::Type{T}, R::Int) where {T} = R == 8 && sizeof(T) <= 4 ? 128 : nothing

# Launches the KernelAbstractions kernel obj. A backend that can bound the
# registers of a kernel adds a method (ext/cuda/tiled_kernel.jl).
_tile_run!(obj, maxregs, args...; ndrange) = obj(args...; ndrange)

function _tiled_launch!(region, formA::Val, formB::Val, alpha, A, B, beta, C, m::Int, n::Int,
                        k::Int, ::Type{TAcc}, r::Val{R}, P::Int) where {TAcc, R}
    S = R * TILE_WG
    backend = KernelAbstractions.get_backend(C)
    # Slices of tps whole tiles; recounted so that none is empty. Without split,
    # one slice of all the tiles.
    tps = cld(cld(k, TILE_WG), P)
    P = cld(cld(k, TILE_WG), tps)
    split = P > 1
    # Rows padded to whole blocks, for _tile_store_partial!'s 4-row stores.
    W = split ? KernelAbstractions.allocate(backend, TAcc, cld(m, S) * S, n, P) : nothing
    # region and the forms are types so that each case compiles its own kernel,
    # without the loads and branches of the others.
    _tile_run!(tiled_kernel!(backend, (TILE_WG, TILE_WG)), _tile_maxregs(TAcc, R),
        C, W, A, B, m, n, k, tps, TAcc, TAcc(alpha), TAcc(beta),
        region, formA, formB, r, Val(split);
        ndrange = _groups(region, m, n, S, P) .* TILE_WG)
    split && tiled_reduce!(backend, (32, 8))(C, W, P, TAcc(alpha), TAcc(beta), region;
                                             ndrange = (m, n))
    return C
end

# Quick returns, the choice of (regs, split) and the launch, for arguments that
# the caller has validated. regs and split are as documented at SYMM_KERNEL!.
function _tiled!(region, formA::Val, formB::Val, alpha, A, B, beta, C, m::Int, n::Int, k::Int;
                 regs::Union{Nothing, Int}, split::Union{Nothing, Int})
    (m == 0 || n == 0) && return C
    (iszero(alpha) || k == 0) && return _scale!(region, beta, C)
    TAcc = _needs_wide_accum(A, B, C) ? Float32 : eltype(C)
    backend = KernelAbstractions.get_backend(C)
    # Checked before _tiled_split divides by a block size made from regs.
    regs === nothing || regs in (2, 4, 8) ||
        throw(ArgumentError("regs must be 2, 4 or 8, got $regs"))
    R, P = regs === nothing ? _tiled_plan(backend, region, TAcc, m, n, k) :
           (regs, backend isa KernelAbstractions.CPU ? 1 : _tiled_split(region, m, n, k, regs))
    split === nothing || (P = split)
    P >= 1 || throw(ArgumentError("split must be at least 1, got $P"))
    # The tiles would take 64 KiB of local memory, more than GPUs allow.
    R == 8 && sizeof(TAcc) > 8 &&
        throw(ArgumentError("regs = 8 needs elements of at most 8 bytes, got $TAcc"))
    R == 2 && return _tiled_launch!(region, formA, formB, alpha, A, B, beta, C, m, n, k, TAcc, Val(2), P)
    R == 4 && return _tiled_launch!(region, formA, formB, alpha, A, B, beta, C, m, n, k, TAcc, Val(4), P)
    return _tiled_launch!(region, formA, formB, alpha, A, B, beta, C, m, n, k, TAcc, Val(8), P)
end
