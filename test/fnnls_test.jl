@testset "Fast NNLS cross-products" begin
    A, b, expected = test_case2()
    @test vec(fnnls_gram(A, b)) ≈ expected atol=1e-7
end
