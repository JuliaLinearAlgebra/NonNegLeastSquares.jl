"""
    x = pivot_comb(A, b; ...)

Solves non-negative least-squares problem by block principal pivoting method
with combinatorial grouping of least-squares problems. Algorithm 2 described
in Kim & Park (2011).

Optional arguments:
* `tol`: absolute tolerance for dual feasibility; default is
  `10^floor(log10(sqrt(eps(real(float(T))))))` (`1e-8` for `Float64`).
* `rtol`: relative tolerance for dual feasibility, scaled per coordinate by the
  un-cancelled magnitude of the gradient terms; default is
  `max(size(A)...) * eps(T)`. Set `rtol=0` to disable relative scaling.
* `max_iter`: maximum number of pivot passes before throwing; default: `30*size(A,2)`
* `P!`: initial guess of passive set; default: `falses(size(A,2), size(B,2))`
Alert: this optional argument, if provided, is mutated to become the final passive set.

References:
    J. Kim and H. Park, Fast nonnegative matrix factorization: An
    active-set-like method and comparisons, SIAM J. Sci. Comput., 33 (2011),
    pp. 3261–3281.
"""
function pivot_comb(
    A,
    B::AbstractMatrix{T};
    tol::Real = _default_pivot_tol(promote_type(eltype(A), T)),
    rtol::Real = _default_pivot_rtol(A, B),
    max_iter::Integer = 30 * size(A, 2),
    P!::AbstractMatrix{Bool} = falses(size(A, 2), size(B, 2)),
) where {T}
    _check_pivot_options(tol, rtol, max_iter)
    size(P!) == (size(A, 2), size(B, 2)) || throw(DimensionMismatch("invalid passive mask size"))

    AtA = A' * A
    AtB = A' * B

    # dimensions, initialize solution
    q, r = size(AtB)
    X = zeros(T, q, r) # primal variables

    # parameters for swapping
    α = fill(3, r)
    β = fill(q + 1, r)

    # Update primal and dual variables
    Y = Matrix{eltype(AtB)}(undef, q, r)
    if any(P!)
        cssls!(AtA, AtB, X, P!)
        mul!(Y, AtA, X)
        Y .-= AtB
    else
        @. Y = -AtB
    end

    # identify infeasible columns of X
    infeasible_cols = Array{Bool}(undef, size(X, 2))
    V = falses(q, r)
    for j in 1:r
        nV = @views _pivot_violations!(V[:, j], P![:, j], X[:, j], Y[:, j], AtA, AtB[:, j], tol, rtol; gram=true)
        infeasible_cols[j] = nV > 0
    end

    iter = 0
    while any(infeasible_cols)
        iter >= max_iter && error("pivot_comb failed to converge within max_iter=$max_iter pivot passes")
        iter += 1

        # check progress
        for j = 1:r
            infeasible_cols[j] || continue
            nV = count(view(V, :, j))

            if nV < β[j]
                # infeasible variables decreased for column j
                β[j] = nV  # store number of infeasible variables
                α[j] = 3   # reset α
            else
                # infeasible variables stayed the same or increased
                if α[j] >= 1
                    α[j] = α[j] - 1 # tolerate increases for α cycles
                else
                    # backup rule
                    i = findlast(view(V, :, j))
                    fill!(view(V, :, j), false)
                    V[i, j] = true
                end
            end
        end

        # Update passive set
        #     P & ~V removes infeasible variables from P
        #     V & ~P moves infeasible variables to the passive set
        @. P! = (P! & !V) | (V & !(P!))

        # Update primal and dual variables
        cssls!(AtA, AtB, X, P!) # overwrite X[P]
        X[(!).(P!)] .= zero(T)
        for j in 1:r
            infeasible_cols[j] || continue
            y = view(Y, :, j)
            mul!(y, AtA, view(X, :, j))
            y .-= view(AtB, :, j)
            nV = @views _pivot_violations!(V[:, j], P![:, j], X[:, j], y, AtA, AtB[:, j], tol, rtol; gram=true)
            infeasible_cols[j] = nV > 0
        end
    end

    X[(!).(P!)] .= zero(T)
    return X
end
