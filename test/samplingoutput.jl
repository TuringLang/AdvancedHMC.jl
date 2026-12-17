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
    for (draw, t) in zip(output.samples, raw[4:2:8])
        @test keys(draw.parameters) == (:variance, :lp)
        @test collect(values(draw.parameters)) == invlink_gdemo(t.z.θ)
        @test draw.stats == merge((lp=t.z.ℓπ.value,), AdvancedHMC.stat(t))
    end

    default = AbstractMCMC.bundle_samples(
        raw, model, sampler, nothing, AbstractMCMC.SamplingOutput
    )
    @test keys(default.samples[1].parameters) == (:param_1, :param_2)
    @test collect(values(default.samples[1].parameters)) == raw[1].z.θ
    transformed = AbstractMCMC.bundle_samples(
        raw,
        model,
        sampler,
        nothing,
        AbstractMCMC.SamplingOutput;
        bijector=θ -> vcat(θ, sum(θ)),
    )
    @test keys(transformed.samples[1].parameters) == (:param_1, :param_2, :param_3)
    @test collect(values(transformed.samples[1].parameters)) ==
        vcat(raw[1].z.θ, sum(raw[1].z.θ))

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
    @test all(draw -> keys(draw.parameters) == (:x, :y), ensemble.samples)
    @test all(s -> s.i == 8, ensemble.sampler_states)
end
