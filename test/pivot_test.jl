@testset "comb" begin
    A, b, x = test_case2()
    x0 = pivot_comb(A, b)
    P! = falses(size(A,2),1)
    x1 = nonneg_lsq(A, b; alg=:pivot, variant=:comb, P!)
    @test x0 == x1
    @test P! != falses(size(A,2),1)
    @test all(x0[(!).(P!)] .== 0)
end

@testset "Pivot pass limit" begin
    A = [1.0 1; 0 1]
    b = [1.0, 2]
    for variant in (:none, :cache, :comb)
        # Both columns enter first. The negative coefficient leaves on pass two.
        @test_throws ErrorException nonneg_lsq(A, b; variant, max_iter=1)
        @test vec(nonneg_lsq(A, b; variant, max_iter=2)) ≈ [0, 1.5]
        @test iszero(nonneg_lsq(A, -b; variant, max_iter=0))
        @test_throws ArgumentError nonneg_lsq(A, b; variant, max_iter=-1)
    end

    mask = reshape([false, true], 2, 1)
    X = nonneg_lsq(A, b; variant=:comb, P! = mask, max_iter=0)
    @test vec(X) ≈ [0, 1.5]
end
