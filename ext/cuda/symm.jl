# Symmetric matrix-matrix multiply on CUDA.
#
# Not included by NextLACUDAExt: symm! runs NextLA's own kernel (src/symm.jl).
# Including this file would send the four BLAS element types to cuBLAS's xSYMM.

function NextLA.symm!(side::Char,
                      uplo::Char,
                      alpha,
                      A::CUDA.StridedCuMatrix{T},
                      B::CUDA.StridedCuMatrix{T},
                      beta,
                      C::CUDA.StridedCuMatrix{T}) where {T<:Union{Float32,Float64,ComplexF32,ComplexF64}}
    m, n, _ = NextLA._symm_dims(side, uplo, A, B, C)
    (m == 0 || n == 0) && return C
    return CUBLAS.symm!(side, uplo, T(alpha), A, B, T(beta), C)
end
