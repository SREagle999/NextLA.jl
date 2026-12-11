export symm!, psymm!, SYMM_KERNEL!

# Symmetric matrix-matrix multiply, reading only the `uplo` triangle of A.
# KernelAbstractions only: no BLAS or vendor library is called.
#   symm!   one launch of the tiled kernel
#   psymm!  recursive 2×2 split: GEMM_ADD! off the diagonal, symm! on it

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
@inline _sym_at(A, r, c, lower::Bool) =
    (lower ? r >= c : r <= c) ? (@inbounds A[r, c]) : (@inbounds A[c, r])

# The tiled matmul of src/gemm/matmul.jl, with A's missing triangle mirrored
# during the tile load.
#   left:  C (N×M) = alpha * A (N×N) * B + beta * C,  R = N
#   right: C (N×M) = alpha * B * A (M×M) + beta * C,  R = M
# I and J are recomputed after each @synchronize because plain locals do not
# survive one on the CPU backend.
@kernel function symm_kernel!(
    C, @Const(A), @Const(B), N::Int, R::Int, M::Int, ::Type{TAcc}, alpha, beta,
    left::Bool, lower::Bool, ::Val{BANK} = Val(1)
) where {TAcc, BANK}

    gi, gj = @index(Group, NTuple)
    i,  j  = @index(Local, NTuple)

    TS = @uniform @groupsize()[1]

    tile1 = @localmem TAcc (TS + BANK, TS)
    tile2 = @localmem TAcc (TS + BANK, TS)

    outval = @private TAcc 1
    @inbounds outval[1] = zero(TAcc)

    @uniform NUM_TILES = cld(R, TS)

    for t in 0:(NUM_TILES - 1)
        I = (gi - 1) * TS + i
        J = (gj - 1) * TS + j
        K = t * TS + j
        if I <= N && K <= R
            @inbounds tile1[i, j] = left ? _sym_at(A, I, K, lower) : B[I, K]
        else
            @inbounds tile1[i, j] = zero(TAcc)
        end

        K = t * TS + i
        if K <= R && J <= M
            @inbounds tile2[i, j] = left ? B[K, J] : _sym_at(A, K, J, lower)
        else
            @inbounds tile2[i, j] = zero(TAcc)
        end

        @synchronize

        I = (gi - 1) * TS + i
        J = (gj - 1) * TS + j
        if I <= N && J <= M
            tmp = zero(TAcc)
            @simd for k in 1:TS
                @inbounds tmp += tile1[i, k] * tile2[k, j]
            end
            outval[1] += tmp
        end

        @synchronize
    end

    I = (gi - 1) * TS + i
    J = (gj - 1) * TS + j
    if I <= N && J <= M
        acc = alpha * outval[1]
        # beta == 0 must not read C.
        @inbounds C[I, J] = iszero(beta) ? acc : acc + beta * C[I, J]
    end
end

"""
    SYMM_KERNEL!(side, uplo, alpha, A, B, beta, C) -> C

The kernel launch behind [`symm!`](@ref). Element types must be isbits. An
all-`Float16` call accumulates in `Float32`. Does not synchronize.
"""
function SYMM_KERNEL!(side::Char, uplo::Char, alpha, A::AbstractMatrix,
                      B::AbstractMatrix, beta, C::AbstractMatrix)
    m, n, k = _symm_dims(side, uplo, A, B, C)
    (m == 0 || n == 0) && return C
    iszero(alpha) && return _symm_scale!(beta, C)
    TAcc = _needs_wide_accum(A, B, C) ? Float32 : eltype(C)
    backend = KernelAbstractions.get_backend(C)
    symm_kernel!(backend, (TILE_DIM, TILE_DIM))(
        C, A, B, m, k, n, TAcc, TAcc(alpha), TAcc(beta), side == 'L', uplo == 'L';
        ndrange = (cld(m, TILE_DIM) * TILE_DIM, cld(n, TILE_DIM) * TILE_DIM))
    return C
end

# C := alpha*X*Y + beta*C. GEMM_ADD! only accumulates, so beta is applied first.
function _gemm_kernel!(C, X, Y, alpha, beta)
    isone(beta) || _symm_scale!(beta, C)
    return GEMM_ADD!(X, Y, C, alpha)
end

const PSYMM_PARALLEL_THRESHOLD = 2048

# Recursive driver behind psymm!. Beta is applied only on the first write to each
# half of C; the halves are disjoint, so they can run as separate tasks.
function _psymm_impl!(side::Char, uplo::Char, alpha, A::AbstractMatrix,
                      B::AbstractMatrix, beta, C::AbstractMatrix,
                      threshold::Int, parallel::Bool)
    k = size(A, 1)
    if k <= threshold
        symm!(side, uplo, alpha, A, B, beta, C)
        return C
    end

    k1 = _rec_split(k)
    r1, r2 = 1:k1, (k1 + 1):k
    A11 = view(A, r1, r1)
    A22 = view(A, r2, r2)
    # One is stored, the other is its lazy transpose. Neither is copied.
    A21 = uplo == 'L' ? view(A, r2, r1) : transpose(view(A, r1, r2))
    A12 = uplo == 'L' ? transpose(view(A, r2, r1)) : view(A, r1, r2)

    spawn = parallel && k1 >= PSYMM_PARALLEL_THRESHOLD

    if side == 'L'
        B1, B2 = view(B, r1, :), view(B, r2, :)
        C1, C2 = view(C, r1, :), view(C, r2, :)
        top = () -> begin
            _psymm_impl!(side, uplo, alpha, A11, B1, beta, C1, threshold, parallel)
            _gemm_kernel!(C1, A12, B2, alpha, true)
        end
        bottom = () -> begin
            _gemm_kernel!(C2, A21, B1, alpha, beta)
            _psymm_impl!(side, uplo, alpha, A22, B2, true, C2, threshold, parallel)
        end
    else
        B1, B2 = view(B, :, r1), view(B, :, r2)
        C1, C2 = view(C, :, r1), view(C, :, r2)
        top = () -> begin
            _psymm_impl!(side, uplo, alpha, A11, B1, beta, C1, threshold, parallel)
            _gemm_kernel!(C1, B2, A21, alpha, true)
        end
        bottom = () -> begin
            _gemm_kernel!(C2, B1, A12, alpha, beta)
            _psymm_impl!(side, uplo, alpha, A22, B2, true, C2, threshold, parallel)
        end
    end

    if spawn
        @sync begin
            Threads.@spawn top()
            Threads.@spawn bottom()
        end
    else
        top()
        bottom()
    end
    return C
end

const SYMM_BLOCK_SIZE = 256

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

"""
    psymm!(side, uplo, alpha, A, B, beta, C, threshold=256; parallel=true) -> C

Recursive SYMM with the same contract as [`symm!`](@ref). Splits `A` 2×2, runs the
off-diagonal products through `GEMM_ADD!`, and recurses on the diagonal blocks
down to `symm!` at `threshold`.

With `parallel = true` on the CPU, the two halves of `C` run as separate tasks
while the split is at least `PSYMM_PARALLEL_THRESHOLD`.
"""
function psymm!(side::Char, uplo::Char, alpha, A::AbstractMatrix, B::AbstractMatrix,
                beta, C::AbstractMatrix, threshold::Int = SYMM_BLOCK_SIZE;
                parallel::Bool = true)
    threshold >= 1 || throw(ArgumentError("threshold must be positive, got $threshold"))
    m, n, _ = _symm_dims(side, uplo, A, B, C)
    (m == 0 || n == 0) && return C
    iszero(alpha) && return _symm_scale!(beta, C)
    cpu = KernelAbstractions.get_backend(C) isa KernelAbstractions.CPU
    par = parallel && cpu && Threads.nthreads() > 1
    return _psymm_impl!(side, uplo, alpha, A, B, beta, C, threshold, par)
end
