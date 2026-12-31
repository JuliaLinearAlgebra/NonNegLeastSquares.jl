using LinearAlgebra: SymTridiagonal
using SparseArrays: sparse

@testset "comb" begin
    A, b, x = test_case2()
    x0 = pivot_comb(A, b)
    P! = falses(size(A,2),1)
    x1 = nonneg_lsq(A, b; alg=:pivot, variant=:comb, P!)
    @test x0 == x1
    @test P! != falses(size(A,2),1)
    @test all(x0[(!).(P!)] .== 0)
end

@testset "Pivot pass limit and option validation" begin
    A = [1.0 1; 0 1]
    b = [1.0, 2]
    for variant in (:none, :cache, :comb)
        # Both columns enter first. The negative coefficient leaves on pass two.
        @test_throws ErrorException nonneg_lsq(A, b; variant, max_iter=1)
        @test vec(nonneg_lsq(A, b; variant, max_iter=2)) ≈ [0, 1.5]
        @test iszero(nonneg_lsq(A, -b; variant, max_iter=0))
        @test_throws ArgumentError nonneg_lsq(A, b; variant, max_iter=-1)
        @test_throws ArgumentError nonneg_lsq(A, b; variant, tol=-1)
        @test_throws ArgumentError nonneg_lsq(A, b; variant, tol=NaN)
        @test_throws ArgumentError nonneg_lsq(A, b; variant, rtol=-1)
        @test_throws ArgumentError nonneg_lsq(A, b; variant, rtol=Inf)
        @test_throws ErrorException nonneg_lsq(A, [NaN, 1.0]; variant)
    end

    mask = reshape([false, true], 2, 1)
    X = nonneg_lsq(A, b; variant=:comb, P! = mask, max_iter=0)
    @test vec(X) ≈ [0, 1.5]
    @test_throws DimensionMismatch nonneg_lsq(A, b; variant=:comb, P! = falses(3, 1))
end

@testset "Pivot tolerance applies only to the gradient" begin
    # Both initial correlations (3, 7) exceed tol. The unrestricted
    # solution (-1, 4) must be refit on column two, even though |-1| < tol.
    A = [1.0 1; 0 1]
    b = [3.0, 4.0]
    for variant in (:none, :cache, :comb)
        x = vec(nonneg_lsq(A, b; variant, tol=2.0))
        @test iszero(x[1])
        @test x[2] ≈ 3.5
    end
end

@testset "Scaled pivot solutions and rtol" begin
    # Issue #51: well-conditioned tridiagonal system across precisions and scales.
    for T in (Float32, Float64), scale in (1, 1e5, 1e8, 1e12)
        A = Matrix(SymTridiagonal(fill(T(0.75), 7), fill(T(0.125), 6)))
        b = A[:, 5] * T(scale)
        for variant in (:none, :cache, :comb)
            x = vec(nonneg_lsq(A, b; variant, max_iter=10))
            @test all(>=(zero(T)), x)
            @test norm(A * x - b) / norm(b) < (T === Float32 ? 1e-4 : 1e-10)
        end
    end

    # Sparse path also handles scaled systems and non-strided RHS cleanly
    # without breaking SPQR dispatch.
    sA = sparse(SymTridiagonal(fill(0.75, 7), fill(0.125, 6)))
    sb = Vector(sA[:, 5] * 1e8)
    for variant in (:none, :cache)
        x = vec(nonneg_lsq(sA, sb; variant, max_iter=10))
        @test all(>=(0), x)
        @test norm(sA * x - sb) / norm(sb) < 1e-10
    end
    storage = [1.0, 99.0, 2.0, 99.0, 0.0, 99.0]
    @test vec(nonneg_lsq(sparse([1.0 1; 0 1; 0 0]), view(storage, 1:2:6))) ≈ [0, 1.5]

    # Decoupled coordinates: a large first row must not mask a genuine -0.5
    # gradient on column three.
    A = [1.0 0 0; 0 1 -1; 0 0 1]
    b = [inv(eps()), 1.0, 0.5]
    for variant in (:none, :cache, :comb)
        x = vec(nonneg_lsq(A, b; variant))
        @test x[2:3] ≈ [1.5, 0.5]
    end

    # Coupled extreme dynamic range: default rtol = max(m,n) * eps(T) still
    # admits column two (resolving the unit residual), and rtol=0 disables
    # relative scaling.
    for T in (Float32, Float64)
        M = T === Float64 ? T(2)^48 : T(2)^19
        D = T[1 -1; 0 1]
        v = T[M, 1]
        x_direct = vec(nonneg_lsq(D, v; variant=:none, tol=zero(T)))
        @test x_direct == T[M + 1, 1]
        @test norm(D * x_direct - v) == 0
        for variant in (:cache, :comb)
            x = vec(nonneg_lsq(D, v; variant, tol=zero(T)))
            @test x[2] > T(0.5)
            @test norm(D * x - v) < T(0.5)
        end
        x_exact = vec(nonneg_lsq(D, v; tol=zero(T), rtol=zero(T)))
        @test x_exact ≈ T[M + 1, 1]
    end

    # Explicit rtol controls whether a scaled gradient violation admits a column:
    # pass 1 gives x = [1e10, 0] and exact g = [0, -1] with scale ≈ 2e10.
    D_rtol = [1.0 -1.0; 0.0 1.0]
    v_rtol = [1e10, 1.0]
    for variant in (:none, :cache, :comb)
        x_loose = vec(nonneg_lsq(D_rtol, v_rtol; variant, rtol=1e-9))
        @test iszero(x_loose[2])
        x_tight = vec(nonneg_lsq(D_rtol, v_rtol; variant, rtol=0))
        @test x_tight ≈ [1e10 + 1, 1.0]
    end
end
