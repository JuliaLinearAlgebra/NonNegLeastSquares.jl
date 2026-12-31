using Test: @test, @testset, @test_throws, @inferred
using LinearAlgebra: norm, opnorm, I
using NonNegLeastSquares: nonneg_lsq
using Random: Random, MersenneTwister
using SparseArrays: sprand

"""
Measure memory allocation within a function to avoid issues
with global variables.
"""
macro wrappedallocs(expr)
    argnames = [gensym() for a in expr.args]
    quote
        function g($(argnames...))
            @allocated $(Expr(expr.head, argnames...))
        end
        $(Expr(:call, :g, [esc(a) for a in expr.args]...))
    end
end

function test_case1()
    A = [ 0.53879488  0.65816267
          0.12873446  0.98669198
          0.24555042  0.00598804
          0.80491791  0.32793762 ]

    b = [0.888, 0.562, 0.255, 0.077]
    x = [0.15512102, 0.69328985]
    return (A, b, x)
end

function test_case2()
    A = [ -0.24  -0.82   1.35   0.36   0.35
          -0.53  -0.20  -0.76   0.98  -0.54
           0.22   1.25  -1.60  -1.37  -1.94
          -0.51  -0.56  -0.08   0.96   0.46
           0.48  -2.25   0.38   0.06  -1.29 ]
    b = [-1.6, 0.19, 0.17, 0.31, -1.27]
    x = [2.2010416, 1.19009924, 0.0, 1.55001345, 0.0]
    return (A, b, x)
end

nnls(A,b; use_parallel=false) = nonneg_lsq(A, b; alg=:nnls, use_parallel)
nnls_gram(A,b; use_parallel=false) = nonneg_lsq(A'*A, A'*b; alg=:nnls, gram=true, use_parallel)
fnnls(A,b; use_parallel=false) = nonneg_lsq(A, b; alg=:fnnls, use_parallel)
fnnls_gram(A,b; use_parallel=false) = nonneg_lsq(A'*A, A'*b; alg=:fnnls, gram=true, use_parallel)
pivot(A,b; use_parallel=false) = nonneg_lsq(A, b; alg=:pivot, use_parallel)
pivot_comb(A,b; use_parallel=nothing) = nonneg_lsq(A, b; alg=:pivot, variant=:comb)  # doesn't support `use_parallel`
pivot_cache(A,b; use_parallel=false) = nonneg_lsq(A, b; alg=:pivot, variant=:cache, use_parallel)
lhdm(A,b; use_parallel=false) = nonneg_lsq(A, b; alg=:lhdm, use_parallel)

algs = [nnls, nnls_gram, fnnls, fnnls_gram, pivot, pivot_comb, pivot_cache, lhdm]

"""
    check_kkt(A, b, result; rtol=sqrt(eps(eltype(result))))

Check the Karush–Kuhn–Tucker (KKT) conditions for minimizing
`½‖Ax - b‖²` subject to `x ≥ 0`. With gradient `g = A' * (A*x - b)`,
an optimum satisfies three conditions.

- Primal feasibility requires `x ≥ 0`.
- Dual feasibility requires `g ≥ 0`.
- Complementary slackness requires `x[i] * g[i] = 0` for every coordinate.

These conditions are necessary and sufficient for this convex problem,
so we can check a solution without choosing a reference minimizer when
several coefficient vectors give the same fit. Require nonnegative coefficients
exactly. For the dual and complementarity checks, scale `rtol`
by the sizes of the terms in the matrix products.
"""
function check_kkt(A, b, result; rtol=sqrt(eps(eltype(result))))
    x = vec(result)
    g = A' * (A*x - b)
    scale = opnorm(A, 1) * (opnorm(A, Inf) * norm(x, Inf) + norm(b, Inf))
    tol = rtol * max(1, scale)
    @test minimum(x) ≥ 0
    @test minimum(g) >= -tol
    @test norm(x .* g, Inf) <= tol * max(1, norm(x, Inf))
end

@testset "Solver agreement" begin
    for f in algs
        for fixture in (test_case1, test_case2)
            A, b, expected = fixture()
            @test vec(f(A, b)) ≈ expected atol=1e-7
        end

        # Repeated columns give different valid coefficients for the same fit.
        A = [1.0 1 0; 0 0 1; 1 1 1; 2 2 1]
        b = A * [1, 0, 2]
        x = vec(f(A, b))
        @test all(>=(0), x)
        @test A*x ≈ b
    end

    rng = MersenneTwister(51)
    for trial in 1:100
        m, n = rand(rng, 1:10, 2)
        A = randn(rng, m, n)
        B = randn(rng, m, 2)
        for f in algs
            X = f(A, B)
            @test size(X) == (n, 2)
            for j in axes(B, 2)
                check_kkt(A, B[:, j], X[:, j])
            end
            if f !== pivot_comb
                @test f(A, B; use_parallel=true) ≈ X
            end
        end
    end
end

@testset "NNLS" begin include("nnls_test.jl") end
@testset "FNNLS" begin include("fnnls_test.jl") end
@testset "Pivot" begin include("pivot_test.jl") end
@testset "Sparse" begin include("sparse_test.jl") end
@testset "LHDM" begin include("lhdm_test.jl") end
@testset "Interface" begin include("interface_test.jl") end
