using ReTest, Random, AdvancedHMC, ForwardDiff, AbstractMCMC

@testset "SamplingOutput contents" begin
    model = AdvancedHMC.LogDensityModel(
        LogDensityProblemsAD.ADgradient(Val(:ForwardDiff), ℓπ_gdemo)
    )
    sampler = HMC(0.05, 4)
    options = (initial_params=zeros(2), n_adapts=0, progress=false, verbose=false)
    raw = AbstractMCMC.sample(MersenneTwister(1), model, sampler, 10; options...)
    output = AbstractMCMC.sample(
        MersenneTwister(1),
        model,
        sampler,
        3;
        options...,
        chain_type=AbstractMCMC.SamplingOutput,
        param_names=["variance", "lp"],
        bijector=invlink_gdemo,
        discard_initial=3,
        thinning=2,
        save_state=true,
    )
    @test size(output.samples) == (3, 1)
    @test output.iterations == 4:2:8
    @test output.sampling_stats[1] isa AbstractMCMC.SamplingStats
    @test output.sampler_states[1].i == 8
    @test keys(output.samples[1]) == (:params, :param_names, :stats)
    @test output.samples[1].param_names isa Vector{Symbol}
    @test output.samples[1].param_names == [:variance, :lp]
    @test all(draw -> draw.param_names === output.samples[1].param_names, output.samples)
    for (draw, t) in zip(output.samples, raw[4:2:8])
        @test draw.params == invlink_gdemo(t.z.θ)
        @test draw.stats == merge((lp=t.z.ℓπ.value,), AdvancedHMC.stat(t))
    end

    default = AbstractMCMC.bundle_samples(
        raw, model, sampler, nothing, AbstractMCMC.SamplingOutput
    )
    @test default.samples[1].param_names == [:param_1, :param_2]
    @test all(draw.params === t.z.θ for (draw, t) in zip(default.samples, raw))
    transformed = AbstractMCMC.bundle_samples(
        raw,
        model,
        sampler,
        nothing,
        AbstractMCMC.SamplingOutput;
        bijector=θ -> vcat(θ, sum(θ)),
    )
    @test transformed.samples[1].param_names == [:param_1, :param_2, :param_3]
    @test transformed.samples[1].params == vcat(raw[1].z.θ, sum(raw[1].z.θ))
    @test_throws ArgumentError AbstractMCMC.bundle_samples(
        raw,
        model,
        sampler,
        nothing,
        AbstractMCMC.SamplingOutput;
        param_names=[:x, :y],
        bijector=θ -> vcat(θ, sum(θ)),
    )

    ensemble = AbstractMCMC.sample(
        MersenneTwister(1),
        model,
        sampler,
        AbstractMCMC.MCMCSerial(),
        3,
        2;
        options...,
        initial_params=[zeros(2), zeros(2)],
        chain_type=AbstractMCMC.SamplingOutput,
        param_names=[:x, :y],
        discard_initial=3,
        thinning=2,
        save_state=true,
    )
    @test size(ensemble.samples) == (3, 2)
    @test ensemble.iterations == 4:2:8
    @test all(draw -> draw.param_names == [:x, :y], ensemble.samples)
    @test all(s -> s.i == 8, ensemble.sampler_states)
end
