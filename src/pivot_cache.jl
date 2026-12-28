"""
    x = pivot_cache(A, b; ...)

Solve non-negative least-squares problem by block principal pivoting method
(Algorithm 1) described in Kim & Park (2011).

Optional arguments:
* `tol` tolerance for nonnegativity constraints;
 default for `AbstractFloat` types is `10^floor(log10(eps(T)^0.5))`,
 which is `1e-8` for `Float64`, otherwise reverts to `1e-8`.
* `max_iter` maximum number of pivot passes before throwing, default `30 * size(A,2)`

References:
    J. Kim and H. Park, Fast nonnegative matrix factorization: An
    active-set-like method and comparisons, SIAM J. Sci. Comput., 33 (2011),
    pp. 3261–3281. https://doi.org/10.1137/110821172
"""
function pivot_cache(
    AtA,
    Atb::AbstractVector{T};
    tol::Real = (real(T) <: AbstractFloat) ? 10^floor(log10(eps(real(T))^0.5)) : 1e-8,
    max_iter::Integer=30 * size(AtA,2),
) where {T}
    max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative"))

    # dimensions, initialize solution
    q = size(AtA,1)

    x = zeros(T, q) # primal variables
    y = -Atb # dual variables

    # parameters for swapping
    α = 3
    β = q+1

    # Store indices for the passive set, P
    #    we want Y[P] == 0, X[P] >= 0
    #    we want X[~P]== 0, Y[~P] >= 0
    P = falses(q)

    # identify indices of infeasible variables
    V = @. (P & (x < -tol)) | (!P & (y < -tol))
    nV = sum(V)

    iter = 0
    while nV > 0
        iter >= max_iter && error("pivot_cache failed to converge within max_iter=$max_iter pivot passes")
        iter += 1

        if nV < β
            # infeasible variables decreased
            β = nV  # store number of infeasible variables
            α = 3   # reset α
        else
            # infeasible variables stayed the same or increased
            if α >= 1
                α = α-1 # tolerate increases for α cycles
            else
                # backup rule
                i = findlast(V)
                if i !== nothing
                    V = falses(q)
                    V[i] = true
                else
                    error("V had no true values")
                end
            end
        end

        # update passive set
        #     P & ~V removes infeasible variables from P
        #     V & ~P  moves infeasible variables in ~P to P
        @. P = (P & !V) | (V & !P)

        # update primal/dual variables
        if !all(!, P)
            x[P] = _get_primal_dual(AtA, Atb, P)
        end
        #x[(!).(P)] = 0.0
        y[(!).(P)] = AtA[(!).(P),P]*x[P] - Atb[(!).(P)]
        #y[P] = 0.0

        # check infeasibility
        @. V = (P & (x < -tol)) | (!P & (y < -tol))
        nV = sum(V)
    end

    x[(!).(P)] .= zero(eltype(x))
    return x
end

@inline function _get_primal_dual(AtA::SparseArrays.SparseMatrixCSC, Atb, P)
    return qr(AtA[P,P]) \ Atb[P]
end

@inline function _get_primal_dual(AtA, Atb, P)
    return pinv(AtA[P,P])*Atb[P]
end


# if multiple right hand sides are provided, solve each problem separately.
function pivot_cache(
    A,
    B::AbstractMatrix{T};
    gram::Bool = false,
    use_parallel::Bool = true,
    max_iter::Integer=30*size(A,2),
    kwargs...
) where {T}
    max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative"))

    n = size(A,2)
    k = size(B,2)

    if gram
        # A,B are actually Gram matrices
        AtA = A
        AtB = B
    else
        # cache matrix computations
        AtA = A'*A
        AtB = A'*B
    end

    # compute result for each column
    X = Array{T}(undef,n,k)
    if use_parallel && k > 1 && Threads.nthreads() > 1
        let AtA = AtA, AtB = AtB     # julia#15276
            Threads.@threads for i = 1:k
                X[:,i] = pivot_cache(AtA, AtB[:,i]; max_iter, kwargs...)
            end
        end
    else
        for i = 1:k
            X[:,i] = pivot_cache(AtA, AtB[:,i]; max_iter, kwargs...)
        end
    end

    return X
end
