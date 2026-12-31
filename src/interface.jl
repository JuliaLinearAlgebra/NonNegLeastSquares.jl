"""
    X = nonneg_lsq(A, B; gram=false, alg=:pivot, variant=:none, use_parallel=true, kwargs...)
    X = nonneg_lsq(A'*A, A'*B; gram=true, ...)

Computes the matrix `X` that minimizes `vecnorm(A*X - B)` subject to
`X .>= 0`, where `A` is an (m-by-k) matrix and `B` is a (m-by-n) matrix.
Alternatively one can supply a vector `b`.

Optional arguments
------------------
`alg`: a symbol specifying the algorithm to be used

- `:pivot`: Block-pivoting active-set-like method (Kim & Park, 2011)
- `:fnnls`: Fast active-set method (Bro & De Jong, 1997)
- `:nnls`: Classic active-set method (Lawson & Hanson, 1974)
- `:admm`: Alternating Direction Method of Multipliers (e.g., Boyd et al., 2011)

`variant`: a symbol specifying the variant (applicable only to `alg=:pivot`, with potential values `:comb` or `:cache`)

`gram`: a boolean that should be set to `true` if one is supplying Gram matrices `A'*A`,`A'*B` instead of the data matrices `A`,`B`.

`tol`: absolute gradient tolerance for pivoting (default `10^floor(log10(sqrt(eps(real(float(T))))))`, i.e., `1e-8` for `Float64`).
Pivoting requires nonnegative coefficients even when `tol` is positive.

`rtol`: relative gradient tolerance for pivoting (default `max(size(A)...) * eps(real(float(T)))`), scaled per coordinate by the un-cancelled magnitude of the gradient terms. Set `rtol=0` to disable relative scaling.

`max_iter`: iteration limit. Pivot methods throw if a further pass is needed.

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

    # Check variant input
    if variant != :none
        if !(variant == :comb || variant == :cache)
            warn("Specified algorithm variant, :",variant," is not recognized.")
        elseif alg != :pivot
            warn("Algorithm variant, :",variant,", is not recognized for the specied algorithm, :",alg)
        end
    end

    if gram && alg == :nnls
        alg = :fnnls # fnnls is nnls using Gram matrices
    elseif gram && alg == :pivot
        alg = :pivot_cache # pivot_cache is pivot using Gram matrices
    elseif gram && !(alg in [:pivot_cache,:fnnls])
        error("Using the Gram interface is only allowed for the nnls, fnnls, and pivot algorithms.")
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
