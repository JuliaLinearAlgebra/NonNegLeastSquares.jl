@testset "Gram input and interface validation" begin
    A = [1.0 1; 0 1]
    b = [1.0, 2]
    G, c = A'A, A'b
    # Treating G and c as raw data gives 1.4 instead of 1.5.
    @test vec(nonneg_lsq(G, c; gram=true)) ≈ [0, 1.5]
    for alg in (:pivot, :nnls, :fnnls)
        @test nonneg_lsq(G, [c 2c]; alg, gram=true) ≈ [0 0; 1.5 3]
    end
    @test nonneg_lsq(G, c; variant=:cache, gram=true) ≈ nonneg_lsq(A, b; variant=:cache)
    @test_throws ArgumentError nonneg_lsq(G, c; variant=:comb, gram=true)
    @test_throws ArgumentError nonneg_lsq(G, c; alg=:lhdm, gram=true)
    @test_throws ArgumentError nonneg_lsq(A, b; variant=:unknown)
    @test_throws ArgumentError nonneg_lsq(A, b; alg=:nnls, variant=:cache)
    @test_throws ArgumentError nonneg_lsq(A, b; alg=:unknown)
    @test_throws DimensionMismatch nonneg_lsq(ones(2, 3), c; gram=true)
    @test_throws DimensionMismatch nonneg_lsq(G, ones(3); gram=true)
end
