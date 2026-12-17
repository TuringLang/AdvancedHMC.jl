using ReTest, Random, AdvancedHMC, ForwardDiff, AbstractMCMC

@testset "SamplingOutput contents" begin
    model = AdvancedHMC.LogDensityModel(
        LogDensityProblemsAD.ADgradient(Val(:ForwardDiff), ℓπ_gdemo)
    )
    sampler = HMC(0.05, 4)
    options = (initial_params=zeros(2), n_adapts=0, progress=false, verbose=false)
    # Changes the length, so names must be counted after `bijector`.
    bijector = θ -> vcat(θ, sum(θ))
    raw = AbstractMCMC.sample(MersenneTwister(1), model, sampler, 5; options...)
    output = AbstractMCMC.sample(
        MersenneTwister(1),
        model,
        sampler,
        3;
        options...,
        chain_type=AbstractMCMC.SamplingOutput,
        bijector,
        discard_initial=2,
    )
    @test output.iterations == 3:5
    @test [(d.params, d.param_names, d.stats) for d in vec(output.samples)] == [
        (
            bijector(t.z.θ),
            [:param_1, :param_2, :param_3],
            merge((lp=t.z.ℓπ.value,), AdvancedHMC.stat(t)),
        ) for t in raw[3:5]
    ]
    @test all(d -> d.param_names === first(output.samples).param_names, output.samples)

    bundle(; kwargs...) = AbstractMCMC.bundle_samples(
        raw, model, sampler, nothing, AbstractMCMC.SamplingOutput; bijector, kwargs...
    )
    @test first(bundle(; param_names=["x" "y" "z"]).samples).param_names == [:x, :y, :z]
    @test_throws ArgumentError("expected 3 parameter names, got 2") bundle(;
        param_names=[:x, :y]
    )
end
