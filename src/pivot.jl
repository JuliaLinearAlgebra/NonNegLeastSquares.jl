"""
x = pivot(A, b; ...)

Solves non-negative least-squares problem by block principal pivoting method
(Algorithm 1) described in Kim & Park (2011).

Optional arguments:
    tol: absolute tolerance for dual feasibility; default is
        `10^floor(log10(sqrt(eps(real(float(T))))))` (`1e-8` for `Float64`)
    rtol: relative tolerance for dual feasibility, scaled per coordinate by the
        un-cancelled magnitude of the gradient terms; default is
        `max(size(A)...) * eps(T)`. Set `rtol=0` to disable relative scaling.
    max_iter: maximum number of pivot passes before throwing

References:
    J. Kim and H. Park, Fast nonnegative matrix factorization: An
    active-set-like method and comparisons, SIAM J. Sci. Comput., 33 (2011),
    pp. 3261–3281.
"""
function pivot(A,
               b::AbstractVector{T};
               tol::Real = _default_pivot_tol(promote_type(eltype(A), T)),
               rtol::Real = _default_pivot_rtol(A, b),
               max_iter::Integer = 30 * size(A, 2)) where {T}
    _check_pivot_options(tol, rtol, max_iter)

    # dimensions, initialize solution
    p, q = size(A)

    x = zeros(T, q) # primal variables
    y = -(A' * b)   # dual variables

    # parameters for swapping
    α = 3
    β = q + 1

    # Store indices for the passive set, P
    #    we want Y[P] == 0, X[P] >= 0
    #    we want X[~P]== 0, Y[~P] >= 0
    P = falses(q)
    V = falses(q)
    nV = _pivot_violations!(V, P, x, y, A, b, tol, rtol)

    nV == 0 && return x
    residual = Vector{eltype(y)}(undef, p)
    row_scale = Vector{eltype(y)}(undef, p)
    iter = 0
    while nV > 0
        iter >= max_iter && error("pivot failed to converge within max_iter=$max_iter pivot passes")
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
            AP = _passive_cols(A, P)
            xp = AP \ b
            x[P] = xp
            mul!(residual, AP, xp)
            residual .-= b
        else
            @. residual = -b
        end
        mul!(y, A', residual)
        nV = _pivot_violations!(V, P, x, y, A, b, tol, rtol; row_scale)
    end

    return x
end


## if multiple right hand sides are provided, solve each problem separately.
function pivot(A,
               B::AbstractMatrix{T};
               use_parallel = true,
               tol::Real = _default_pivot_tol(promote_type(eltype(A), T)),
               rtol::Real = _default_pivot_rtol(A, B),
               max_iter::Integer = 30 * size(A, 2)) where {T}
    _check_pivot_options(tol, rtol, max_iter)

    n = size(A, 2)
    k = size(B, 2)

    # compute result for each column
    X = Array{T}(undef, n, k)
    if use_parallel && k > 1 && Threads.nthreads() > 1
        Threads.@threads for i = 1:k
            X[:, i] = pivot(A, _pivot_rhs(A, view(B, :, i)); tol, rtol, max_iter)
        end
    else
        for i = 1:k
            X[:, i] = pivot(A, _pivot_rhs(A, view(B, :, i)); tol, rtol, max_iter)
        end
    end

    return X
end

function _default_pivot_tol(::Type{T}) where {T}
    RT = real(float(T))
    return RT(10)^floor(log10(sqrt(eps(RT))))
end

function _default_pivot_rtol(A, b)
    T = real(float(promote_type(eltype(A), eltype(b))))
    return max(size(A)...) * eps(T)
end

function _check_pivot_options(tol, rtol, max_iter)
    max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative"))
    isfinite(tol) && tol >= 0 || throw(ArgumentError("tol must be finite and nonnegative"))
    isfinite(rtol) && rtol >= 0 || throw(ArgumentError("rtol must be finite and nonnegative"))
end

# Use a view for dense matrices to avoid an extra matrix copy before `\` copies
# into its factorization workspace. Materialize a CSC slice for sparse inputs so
# `\` dispatches to SuiteSparse instead of generic `qr(::SubArray, ColumnNorm())`.
_passive_cols(A, P) = SparseArrays.issparse(A) ? A[:, P] : @view A[:, P]

# SuiteSparse SPQR requires a dense StridedVector RHS.
_pivot_rhs(A, b) = SparseArrays.issparse(A) && !(b isa StridedVector) ? collect(b) : b

# Enforce primal feasibility (`x[i] >= 0`) strictly on passive variables.
# For inactive variables (`i ∉ P`), allow `tol + rtol * s_i` where `s_i` is the
# componentwise un-cancelled magnitude of the terms forming `g[i]`:
# `|A[:, i]|' * (|A| * |x| + |b|)` (or `|G[:, i]|' * |x| + |c[i]|` for Gram inputs).
function _pivot_violations!(V, P, x, gradient, A, b, tol, rtol;
                            gram::Bool=false, row_scale=nothing)
    if !any(P)
        all(isfinite, gradient) || error("nonfinite pivot gradient")
        @. V = gradient < -tol
        return count(V)
    end

    scaled = false
    for i in eachindex(x)
        isfinite(x[i]) && isfinite(gradient[i]) || error("nonfinite pivot solution or gradient")
        if P[i]
            V[i] = x[i] < 0
        elseif gradient[i] >= -tol
            V[i] = false
        elseif iszero(rtol)
            V[i] = true
        else
            if !gram && !scaled
                _row_scale!(row_scale, A, x, b)
                scaled = true
            end
            magnitude = gram ? (_abs_dot(A, i, x) + abs(b[i])) : _abs_dot(A, i, row_scale)
            isfinite(magnitude) || error("nonfinite pivot gradient scale")
            V[i] = -gradient[i] > tol + rtol * magnitude
        end
    end
    return count(V)
end

function _row_scale!(scale, A, x, b)
    @. scale = abs(b)
    for j in eachindex(x)
        iszero(x[j]) && continue
        axj = abs(x[j])
        for (i, value) in _column_entries(A, j)
            scale[i] += abs(value) * axj
        end
    end
    return scale
end

function _abs_dot(A, j, v)
    result = zero(promote_type(eltype(A), eltype(v)))
    for (i, value) in _column_entries(A, j)
        result += abs(value) * abs(v[i])
    end
    return result
end

_column_entries(A, j) = pairs(view(A, :, j))

function _column_entries(A::SparseArrays.SparseMatrixCSC, j)
    indices = SparseArrays.nzrange(A, j)
    rows = view(SparseArrays.rowvals(A), indices)
    values = view(SparseArrays.nonzeros(A), indices)
    return zip(rows, values)
end
