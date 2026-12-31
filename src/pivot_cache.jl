"""
    x = pivot_cache(A, b; ...)

Solve non-negative least-squares problem by block principal pivoting method
(Algorithm 1) described in Kim & Park (2011).

Optional arguments:
* `tol`: absolute tolerance for dual feasibility;
  default is `10^floor(log10(sqrt(eps(real(float(T))))))` (`1e-8` for `Float64`).
* `rtol`: relative tolerance for dual feasibility, scaled per coordinate by the
  un-cancelled magnitude of the gradient terms; default is
  `max(size(A)...) * eps(T)`. Set `rtol=0` to disable relative scaling.
* `max_iter`: maximum number of pivot passes before throwing, default `30 * size(A,2)`

References:
    J. Kim and H. Park, Fast nonnegative matrix factorization: An
    active-set-like method and comparisons, SIAM J. Sci. Comput., 33 (2011),
    pp. 3261–3281. https://doi.org/10.1137/110821172
"""
function pivot_cache(
    AtA,
    Atb::AbstractVector{T};
    tol::Real = _default_pivot_tol(promote_type(eltype(AtA), T)),
    rtol::Real = _default_pivot_rtol(AtA, Atb),
    max_iter::Integer = 30 * size(AtA, 2),
) where {T}
    _check_pivot_options(tol, rtol, max_iter)

    # dimensions, initialize solution
    q = size(AtA, 1)

    x = zeros(T, q) # primal variables
    y = -Atb # dual variables

    # parameters for swapping
    α = 3
    β = q + 1

    # Store indices for the passive set, P
    #    we want Y[P] == 0, X[P] >= 0
    #    we want X[~P]== 0, Y[~P] >= 0
    P = falses(q)
    V = falses(q)
    nV = _pivot_violations!(V, P, x, y, AtA, Atb, tol, rtol; gram=true)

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
                α = α - 1 # tolerate increases for α cycles
            else
                # backup rule
                i = findlast(V)
                if i !== nothing
                    fill!(V, false)
                    V[i] = true
                else
                    error("V had no true values")
                end
            end
        end

        # update passive set
        #     P & ~V removes infeasible variables from P
        #     V & ~P moves infeasible variables in ~P to P
        @. P = (P & !V) | (V & !P)

        # update primal/dual variables
        fill!(x, zero(T))
        if any(P)
            x[P] = _get_primal_dual(AtA, Atb, P)
        end
        mul!(y, AtA, x)
        y .-= Atb
        nV = _pivot_violations!(V, P, x, y, AtA, Atb, tol, rtol; gram=true)
    end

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
    tol::Real = _default_pivot_tol(promote_type(eltype(A), T)),
    rtol::Real = _default_pivot_rtol(A, B),
    max_iter::Integer = 30 * size(A, 2),
) where {T}
    _check_pivot_options(tol, rtol, max_iter)

    n = size(A, 2)
    k = size(B, 2)

    if gram
        # A,B are actually Gram matrices
        AtA = A
        AtB = B
    else
        # cache matrix computations
        AtA = A' * A
        AtB = A' * B
    end

    # compute result for each column
    X = Array{T}(undef, n, k)
    if use_parallel && k > 1 && Threads.nthreads() > 1
        let AtA = AtA, AtB = AtB     # julia#15276
            Threads.@threads for i = 1:k
                X[:, i] = pivot_cache(AtA, view(AtB, :, i); tol, rtol, max_iter)
            end
        end
    else
        for i = 1:k
            X[:, i] = pivot_cache(AtA, view(AtB, :, i); tol, rtol, max_iter)
        end
    end

    return X
end
