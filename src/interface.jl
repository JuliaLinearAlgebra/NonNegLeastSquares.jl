"""
    X = nonneg_lsq(A, B; gram=false, alg=:pivot, variant=:none, use_parallel=true, kwargs...)
    X = nonneg_lsq(A'*A, A'*B; gram=true, ...)

Computes the matrix `X` that minimizes `norm(A*X - B)` subject to
`X .>= 0`, where `A` is an (m-by-k) matrix and `B` is a (m-by-n) matrix.
Alternatively one can supply a vector `b`.

Optional arguments
------------------
`alg`: a symbol specifying the algorithm to be used

- `:pivot`: Block-pivoting active-set-like method (Kim & Park, 2011)
- `:fnnls`: Fast active-set method (Bro & De Jong, 1997)
- `:nnls`: Classic active-set method (Lawson & Hanson, 1974)
- `:lhdm`: Lawson–Hanson with deviation maximization (Dessole et al., 2023)

`variant`: a symbol specifying the variant (applicable only to `alg=:pivot`, with potential values `:comb` or `:cache`)

`gram`: a boolean that should be set to `true` if one is supplying Gram matrices `A'*A`,`A'*B` instead of the data matrices `A`,`B`.

`tol:` tolerance for nonnegativity constraints

`max_iter:` maximum number of iterations before function gives up

`use_parallel`: use threading if `B` has multiple columns and `Threads.nthreads() > 1`.
"""
function nonneg_lsq(
        A,
        B;
        alg::Symbol = :pivot,
        variant::Symbol = :none,
        gram::Bool = false,
        kwargs...
    )

    variant in (:none, :cache, :comb) || throw(ArgumentError("unknown variant: $variant"))
    if alg !== :pivot && variant !== :none
        throw(ArgumentError("variant only applies to pivoting"))
    end
    if gram
        size(A, 1) == size(A, 2) || throw(DimensionMismatch("Gram matrix must be square"))
        size(A, 1) == size(B, 1) || throw(DimensionMismatch("Gram inputs must have matching rows"))
        if alg === :pivot && variant !== :comb
            return pivot_cache(A, B; gram=true, kwargs...)
        elseif alg in (:nnls, :fnnls)
            return fnnls(A, B; gram=true, kwargs...)
        end
        throw(ArgumentError("unsupported algorithm or variant for Gram input"))
    end

    if alg == :nnls
        return nnls(A, B; kwargs...)
    elseif alg == :fnnls
        return fnnls(A, B; gram=gram, kwargs...)
    elseif alg == :pivot && variant == :cache
        return pivot_cache(A, B; gram=gram, kwargs...)
    elseif alg == :pivot && variant == :comb
        return pivot_comb(A, B; kwargs...)
    elseif alg == :pivot
        return pivot(A, B; kwargs...)
    elseif alg == :lhdm
        return lhdm(A, B; kwargs...)
    else
        throw(ArgumentError("Specified algorithm $alg not recognized."))
    end
end

# If second input is a vector, convert it to a matrix
nonneg_lsq(A, b::AbstractVector; kwargs...) =
    nonneg_lsq(A, reshape(b, length(b), 1); kwargs...)
