export symm!, SYMM_KERNEL!

# Symmetric matrix-matrix multiply, reading only the `uplo` triangle of A.
# KernelAbstractions only: no BLAS or vendor library is called.
# symm! is one launch of the tiled kernel.

# Validates and returns (m, n, k): C and B are m×n, A is k×k.
# Thwese are based on previous files, although they may not be strictly necessary.
@inline function _symm_dims(side::Char, uplo::Char, A::AbstractMatrix,
                            B::AbstractMatrix, C::AbstractMatrix)
    (side == 'L' || side == 'R') || throw(ArgumentError("Unsupported side flag `$side`"))
    (uplo == 'U' || uplo == 'L') || throw(ArgumentError("Unsupported uplo flag `$uplo`"))
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("symm!: A must be square"))
    size(B) == size(C) ||
        throw(DimensionMismatch("symm!: B has size $(size(B)) but C has size $(size(C))"))
    m, n = size(C)
    k = side == 'L' ? m : n
    size(A, 1) == k ||
        throw(DimensionMismatch("symm!: A is $(size(A)) but side='$side' needs $k×$k for C of size $(size(C))"))
    # Required by @localmem.
    isbitstype(eltype(C)) ||
        throw(ArgumentError("symm!: element type $(eltype(C)) is not isbits"))
    return m, n, k
end

# C := beta*C. beta == 0 overwrites, clearing any NaN in C.
function _symm_scale!(beta, C::AbstractMatrix)
    if iszero(beta)
        fill!(C, zero(eltype(C)))
    elseif !isone(beta)
        C .*= beta
    end
    return C
end

# A[r, c] of the full symmetric matrix, read from the stored triangle only.
# The indices are selected, not the load, so work-items do not branch apart.
@inline function _sym_at(A, r, c, lower::Bool)
    stored = lower ? r >= c : r <= c
    return @inbounds A[ifelse(stored, r, c), ifelse(stored, c, r)]
end

# Work-items per side of a workgroup, and the depth of a tile.
const SYMM_WG = 16

# The helpers below are separate functions because a closure inside the kernel
# would capture its reassigned locals, which allocates and does not compile for
# a GPU. Tuples of constant length stay in registers.

# The R values of tile column k that belong to work-item i.
@inline _symm_tile(tile, i, k, ::Val{R}) where {R} =
    ntuple(r -> (@inbounds tile[i + (r - 1) * SYMM_WG, k]), Val(R))

# acc += a * transpose(b), with the R×R acc stored by columns.
@inline _symm_rank1(acc::NTuple{RR}, a::NTuple{R}, b::NTuple{R}) where {RR, R} =
    ntuple(q -> (@inbounds muladd(a[(q - 1) % R + 1], b[(q - 1) ÷ R + 1], acc[q])), Val(RR))

@inline function _symm_block(acc, tile1, tile2, i, j, r::Val)
    for k in 1:SYMM_WG
        acc = _symm_rank1(acc, _symm_tile(tile1, i, k, r), _symm_tile(tile2, j, k, r))
    end
    return acc
end

@inline _symm_zeros(::Type{T}, ::Val{RR}) where {T, RR} = ntuple(_ -> zero(T), Val(RR))

@inline function _symm_store!(C, acc::NTuple{RR}, I0, J0, N, M, alpha, beta, ::Val{R}) where {RR, R}
    ntuple(Val(RR)) do q
        I = I0 + ((q - 1) % R) * SYMM_WG
        J = J0 + ((q - 1) ÷ R) * SYMM_WG
        if I <= N && J <= M
            v = @inbounds alpha * acc[q]
            # beta == 0 must not read C.
            @inbounds C[I, J] = iszero(beta) ? v : muladd(beta, C[I, J], v)
        end
        nothing
    end
    return nothing
end

# Tiled matmul with A's missing triangle mirrored during the tile load.
#   left:  C (N×M) = alpha * A (N×N) * B + beta * C,  K = N
#   right: C (N×M) = alpha * B * A (M×M) + beta * C,  K = M
#
# A workgroup computes an S×S block of C, S = R*SYMM_WG, and each work-item an
# R×R share of it in registers: the elements (i, j) + SYMM_WG*(0:R-1). Reading
# local memory is the bottleneck, and R values from each tile feed R² muladds, so
# the reads per muladd fall as 2/R. The stride of SYMM_WG makes neighbouring
# work-items read neighbouring addresses.
#
# tile1 is S×SYMM_WG, rows of the left operand. tile2 holds the right operand
# transposed, so both are read down columns.
#
# Indices are recomputed after each @synchronize because plain locals do not
# survive one on the CPU backend.
@kernel function symm_kernel!(
    C, @Const(A), @Const(B), N::Int, K::Int, M::Int, ::Type{TAcc}, alpha, beta,
    left::Bool, lower::Bool, ::Val{R}
) where {TAcc, R}

    gi, gj = @index(Group, NTuple)
    i,  j  = @index(Local, NTuple)

    tile1 = @localmem TAcc (R * SYMM_WG, SYMM_WG)
    tile2 = @localmem TAcc (R * SYMM_WG, SYMM_WG)

    acc = @private NTuple{R * R, TAcc} 1
    @inbounds acc[1] = _symm_zeros(TAcc, Val(R * R))

    for t in 0:(cld(K, SYMM_WG) - 1)
        I0 = (gi - 1) * R * SYMM_WG + i
        J0 = (gj - 1) * R * SYMM_WG + j

        k1 = t * SYMM_WG + j
        for r in 0:(R - 1)
            I = I0 + r * SYMM_WG
            @inbounds tile1[i + r * SYMM_WG, j] = (I <= N && k1 <= K) ?
                TAcc(left ? _sym_at(A, I, k1, lower) : B[I, k1]) : zero(TAcc)
        end

        k2 = t * SYMM_WG + i
        for r in 0:(R - 1)
            J = J0 + r * SYMM_WG
            @inbounds tile2[j + r * SYMM_WG, i] = (J <= M && k2 <= K) ?
                TAcc(left ? B[k2, J] : _sym_at(A, k2, J, lower)) : zero(TAcc)
        end

        @synchronize

        @inbounds acc[1] = _symm_block(acc[1], tile1, tile2, i, j, Val(R))

        @synchronize
    end

    I0 = (gi - 1) * R * SYMM_WG + i
    J0 = (gj - 1) * R * SYMM_WG + j
    @inbounds _symm_store!(C, acc[1], I0, J0, N, M, alpha, beta, Val(R))
end

# The helpers of the overlapped kernel. Inlining is forced: a tuple that crosses a
# real call goes through memory, which cost up to 14x here.
@inline _symm_tile_inl(tile, i, k, ::Val{R}) where {R} =
    ntuple(r -> (@inline; @inbounds tile[i + (r - 1) * SYMM_WG, k]), Val(R))

@inline _symm_rank1_inl(acc::NTuple{RR}, a::NTuple{R}, b::NTuple{R}) where {RR, R} =
    ntuple(q -> (@inline; @inbounds muladd(a[(q - 1) % R + 1], b[(q - 1) ÷ R + 1], acc[q])), Val(RR))

# Two tile columns per step: the reads of the second start while the muladds of
# the first run. The tile starts after column `off`.
@inline function _symm_block2(acc, tile1, tile2, i, j, off, r::Val)
    k = off + 1
    while k <= off + SYMM_WG
        a1 = @inline _symm_tile_inl(tile1, i, k, r)
        b1 = @inline _symm_tile_inl(tile2, j, k, r)
        a2 = @inline _symm_tile_inl(tile1, i, k + 1, r)
        b2 = @inline _symm_tile_inl(tile2, j, k + 1, r)
        acc = @inline _symm_rank1_inl(acc, a1, b1)
        acc = @inline _symm_rank1_inl(acc, a2, b2)
        k += 2
    end
    return acc
end

@inline _symm_left_at(A, B, I, k, N, K, left, lower, ::Type{T}) where {T} =
    (I <= N && k <= K) ? T(left ? _sym_at(A, I, k, lower) : @inbounds(B[I, k])) : zero(T)
@inline _symm_right_at(A, B, k, J, M, K, left, lower, ::Type{T}) where {T} =
    (J <= M && k <= K) ? T(left ? @inbounds(B[k, J]) : _sym_at(A, k, J, lower)) : zero(T)

# A work-item's share of a tile of the left operand and of the right one, as tuples.
@inline _symm_load_left(A, B, I0, k, N, K, left, lower, ::Type{T}, ::Val{R}) where {T, R} =
    ntuple(r -> (@inline; _symm_left_at(A, B, I0 + (r - 1) * SYMM_WG, k, N, K, left, lower, T)), Val(R))
@inline _symm_load_right(A, B, J0, k, M, K, left, lower, ::Type{T}, ::Val{R}) where {T, R} =
    ntuple(r -> (@inline; _symm_right_at(A, B, k, J0 + (r - 1) * SYMM_WG, M, K, left, lower, T)), Val(R))

@inline function _symm_tile_set!(tile, v::NTuple{R}, i, k) where {R}
    ntuple(r -> (@inline; @inbounds tile[i + (r - 1) * SYMM_WG, k] = v[r]; nothing), Val(R))
    return nothing
end

# symm_kernel! with the load of each tile overlapped with the muladds of the one
# before, and so one barrier per tile instead of two. Each tile has two buffers
# side by side, used in turn: tile t is in the columns after (t & 1) * SYMM_WG.
#
# The loaded values are stored to local memory only after the muladds. A GPU
# issues in order, so storing them first would wait for the loads.
@kernel function symm_kernel_overlap!(
    C, @Const(A), @Const(B), N::Int, K::Int, M::Int, ::Type{TAcc}, alpha, beta,
    left::Bool, lower::Bool, ::Val{R}
) where {TAcc, R}

    gi, gj = @index(Group, NTuple)
    i,  j  = @index(Local, NTuple)

    tile1 = @localmem TAcc (R * SYMM_WG, 2 * SYMM_WG)
    tile2 = @localmem TAcc (R * SYMM_WG, 2 * SYMM_WG)

    acc = @private NTuple{R * R, TAcc} 1
    @inbounds acc[1] = _symm_zeros(TAcc, Val(R * R))

    v1 = @inline _symm_load_left(A, B, (gi - 1) * R * SYMM_WG + i, j, N, K, left, lower, TAcc, Val(R))
    v2 = @inline _symm_load_right(A, B, (gj - 1) * R * SYMM_WG + j, i, M, K, left, lower, TAcc, Val(R))
    @inline _symm_tile_set!(tile1, v1, i, j)
    @inline _symm_tile_set!(tile2, v2, j, i)

    @synchronize

    for t in 0:(cld(K, SYMM_WG) - 2)
        v1 = @inline _symm_load_left(A, B, (gi - 1) * R * SYMM_WG + i, (t + 1) * SYMM_WG + j,
                                     N, K, left, lower, TAcc, Val(R))
        v2 = @inline _symm_load_right(A, B, (gj - 1) * R * SYMM_WG + j, (t + 1) * SYMM_WG + i,
                                      M, K, left, lower, TAcc, Val(R))

        @inbounds acc[1] = @inline _symm_block2(acc[1], tile1, tile2, i, j, (t & 1) * SYMM_WG, Val(R))

        @inline _symm_tile_set!(tile1, v1, i, (1 - (t & 1)) * SYMM_WG + j)
        @inline _symm_tile_set!(tile2, v2, j, (1 - (t & 1)) * SYMM_WG + i)

        @synchronize
    end

    @inbounds acc[1] = @inline _symm_block2(acc[1], tile1, tile2, i, j,
                                            ((cld(K, SYMM_WG) - 1) & 1) * SYMM_WG, Val(R))

    I0 = (gi - 1) * R * SYMM_WG + i
    J0 = (gj - 1) * R * SYMM_WG + j
    @inbounds @inline _symm_store!(C, acc[1], I0, J0, N, M, alpha, beta, Val(R))
end

# Workgroups below which a GPU runs short of work and a smaller R is faster.
# Measured on an L40S (142 compute units): R = 2 wins at n = 512, 4 at 1000 and 8
# from 2048.
const SYMM_MIN_GROUPS = 256

# The largest R that keeps the device busy. R = 8 needs 64 accumulators per
# work-item, too many registers for elements over 4 bytes; nor does it suit a CPU.
function _symm_regs(backend, ::Type{T}, m::Int, n::Int) where {T}
    rmax = sizeof(T) <= 4 && !(backend isa KernelAbstractions.CPU) ? 8 : 4
    for R in (8, 4)
        S = R * SYMM_WG
        R <= rmax && cld(m, S) * cld(n, S) >= SYMM_MIN_GROUPS && return R
    end
    return 2
end

# Whether the four tile buffers of symm_kernel_overlap! fit in 32 KiB, the least
# local memory of the GPUs supported.
_symm_overlap_fits(::Type{T}, R::Int) where {T} = 4 * R * SYMM_WG * SYMM_WG * sizeof(T) <= 32768

# Size from which overlapping pays off at R = 8, on the right side only.
const SYMM_OVERLAP_MIN = 4096

# Measured on an L40S in Float32: overlapping is about 20% faster at R = 2 and 4,
# and 10 to 20% on the right at R = 8 from n = 4096, but no faster or slower elsewhere.
function _symm_overlap(backend, ::Type{T}, side::Char, k::Int, R::Int) where {T}
    backend isa KernelAbstractions.CPU && return false
    _symm_overlap_fits(T, R) || return false
    return R < 8 || (side == 'R' && k >= SYMM_OVERLAP_MIN)
end

function _symm_launch!(side::Char, uplo::Char, alpha, A, B, beta, C, m::Int, n::Int,
                       ::Type{TAcc}, r::Val{R}, overlap::Bool) where {TAcc, R}
    S = R * SYMM_WG
    kernel = overlap ? symm_kernel_overlap! : symm_kernel!
    kernel(KernelAbstractions.get_backend(C), (SYMM_WG, SYMM_WG))(
        C, A, B, m, size(A, 1), n, TAcc, TAcc(alpha), TAcc(beta), side == 'L', uplo == 'L', r;
        ndrange = (cld(m, S) * SYMM_WG, cld(n, S) * SYMM_WG))
    return C
end

"""
    SYMM_KERNEL!(side, uplo, alpha, A, B, beta, C; regs=nothing, overlap=nothing) -> C

The kernel launch behind [`symm!`](@ref). Element types must be isbits. An
all-`Float16` call accumulates in `Float32`. Does not synchronize.

`regs` (2, 4 or 8) is the side of the block of `C` each work-item keeps in
registers; 8 needs elements of at most 8 bytes. By default it follows from the size
of `C` and its element type.

`overlap` chooses whether each tile is loaded during the arithmetic of the one
before. That takes `1024 * regs * sizeof(T)` bytes of local memory, at most 32 KiB.
By default it is used on a GPU where it fits and was measured to be faster.
"""
function SYMM_KERNEL!(side::Char, uplo::Char, alpha, A::AbstractMatrix,
                      B::AbstractMatrix, beta, C::AbstractMatrix;
                      regs::Union{Nothing, Int} = nothing,
                      overlap::Union{Nothing, Bool} = nothing)
    m, n, k = _symm_dims(side, uplo, A, B, C)
    (m == 0 || n == 0) && return C
    iszero(alpha) && return _symm_scale!(beta, C)
    TAcc = _needs_wide_accum(A, B, C) ? Float32 : eltype(C)
    backend = KernelAbstractions.get_backend(C)
    R = regs === nothing ? _symm_regs(backend, TAcc, m, n) : regs
    ov = overlap === nothing ? _symm_overlap(backend, TAcc, side, k, R) : overlap
    # The tiles would take 64 KiB of local memory, more than GPUs allow.
    R == 8 && sizeof(TAcc) > 8 &&
        throw(ArgumentError("regs = 8 needs elements of at most 8 bytes, got $TAcc"))
    ov && R in (2, 4, 8) && !_symm_overlap_fits(TAcc, R) &&
        throw(ArgumentError("overlap = true does not fit in local memory with regs = $R and $TAcc"))
    R == 2 && return _symm_launch!(side, uplo, alpha, A, B, beta, C, m, n, TAcc, Val(2), ov)
    R == 4 && return _symm_launch!(side, uplo, alpha, A, B, beta, C, m, n, TAcc, Val(4), ov)
    R == 8 && return _symm_launch!(side, uplo, alpha, A, B, beta, C, m, n, TAcc, Val(8), ov)
    throw(ArgumentError("regs must be 2, 4 or 8, got $R"))
end

"""
    symm!(side, uplo, alpha, A, B, beta, C) -> C

Symmetric matrix-matrix multiply, in place, for `m×n` `B` and `C`:

- `side = 'L'`: `C := alpha * A * B + beta * C`, with `A` of size `m×m`
- `side = 'R'`: `C := alpha * B * A + beta * C`, with `A` of size `n×n`

Only the `uplo` triangle of `A` (`'U'` or `'L'`) is read. `alpha == 0` reads
neither `A` nor `B`; `beta == 0` overwrites `C` without reading it. `C` must not
alias `A` or `B`. Complex `A` is symmetric, not Hermitian.

Element types must be isbits. Does not synchronize.
"""
function symm!(side::Char, uplo::Char, alpha, A::AbstractMatrix,
               B::AbstractMatrix, beta, C::AbstractMatrix)
    return SYMM_KERNEL!(side, uplo, alpha, A, B, beta, C)
end