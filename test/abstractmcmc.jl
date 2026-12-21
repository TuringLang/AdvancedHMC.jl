using ReTest, Random, AdvancedHMC, ForwardDiff, AbstractMCMC
using Statistics: mean

@testset "AbstractMCMC w/ gdemo" begin
    rng = MersenneTwister(0)
    n_samples = 10_000
    n_adapts = 5_000
    θ_init = randn(rng, 2)

    nuts = NUTS(0.8)
    hmc = HMC(100; integrator=Leapfrog(0.05))
    hmcda = HMCDA(0.8, 0.1)

    integrator = Leapfrog(1e-3)
    κ = AdvancedHMC.make_kernel(nuts, integrator)
    metric = DiagEuclideanMetric(2)
    adaptor = AdvancedHMC.make_adaptor(nuts, metric, integrator)
    custom = HMCSampler(κ, metric, adaptor)

    model = AdvancedHMC.LogDensityModel(
        LogDensityProblemsAD.ADgradient(Val(:ForwardDiff), ℓπ_gdemo)
    )

    @testset "getparams and setparams!!" begin
        t, s = AbstractMCMC.step(rng, model, nuts;)

        θ = AbstractMCMC.getparams(s)
        @test θ == t.z.θ
        new_state = AbstractMCMC.setparams!!(model, s, θ)
        @test new_state.transition.z.θ == θ
        new_state_logπ = new_state.transition.z.ℓπ
        @test new_state_logπ.value == s.transition.z.ℓπ.value
        @test new_state_logπ.gradient == s.transition.z.ℓπ.gradient
        new_state_logκ = new_state.transition.z.ℓκ
        @test new_state_logκ.value == s.transition.z.ℓκ.value
        @test new_state_logκ.gradient == s.transition.z.ℓκ.gradient
        @test new_state.transition.z.r == s.transition.z.r

        new_θ = randn(rng, 2)
        new_state = AbstractMCMC.setparams!!(model, s, new_θ)
        @test AbstractMCMC.getparams(new_state) == new_θ
    end

    @testset "SamplingOutput contents" begin
        options = (initial_params=zeros(2), n_adapts=0, progress=false, verbose=false)
        # Changes the length, so names must be counted after `bijector`.
        bijector = θ -> vcat(θ, sum(θ))
        raw = AbstractMCMC.sample(MersenneTwister(1), model, hmc, 5; options...)
        output = AbstractMCMC.sample(
            MersenneTwister(1),
            model,
            hmc,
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
            raw, model, hmc, nothing, AbstractMCMC.SamplingOutput; bijector, kwargs...
        )
        @test first(bundle(; param_names=["x" "y" "z"]).samples).param_names == [:x, :y, :z]
        @test_throws ArgumentError("expected 3 parameter names, got 2") bundle(;
            param_names=[:x, :y]
        )
    end

    samples_nuts = AbstractMCMC.sample(
        rng,
        model,
        nuts,
        n_adapts + n_samples;
        n_adapts=n_adapts,
        initial_params=θ_init,
        progress=false,
        verbose=false,
    )

    # Error if keyword argument `nadapts` is used
    @test_throws ArgumentError AbstractMCMC.sample(
        rng,
        model,
        nuts,
        n_adapts + n_samples;
        nadapts=n_adapts,
        initial_params=θ_init,
        progress=false,
        verbose=false,
    )
    @test_throws ArgumentError AbstractMCMC.sample(
        rng,
        model,
        nuts,
        MCMCThreads(),
        n_adapts + n_samples,
        2;
        nadapts=n_adapts,
        initial_params=θ_init,
        progress=false,
        verbose=false,
    )

    # Repeated transitions can share parameter arrays; transform without mutation.
    m_est_nuts = mean(samples_nuts[(n_adapts + 1):end]) do t
        invlink_gdemo(t.z.θ)
    end

    @test m_est_nuts ≈ [49 / 24, 7 / 6] atol = RNDATOL

    samples_hmc = AbstractMCMC.sample(
        rng,
        model,
        hmc,
        n_adapts + n_samples;
        n_adapts=n_adapts,
        initial_params=θ_init,
        progress=false,
        verbose=false,
    )

    m_est_hmc = mean(samples_hmc) do t
        invlink_gdemo(t.z.θ)
    end

    @test m_est_hmc ≈ [49 / 24, 7 / 6] atol = RNDATOL

    samples_custom = AbstractMCMC.sample(
        rng,
        model,
        custom,
        n_adapts + n_samples;
        n_adapts=0,
        initial_params=θ_init,
        progress=false,
        verbose=false,
    )

    m_est_custom = mean(samples_custom[(n_adapts + 1):end]) do t
        invlink_gdemo(t.z.θ)
    end

    @test m_est_custom ≈ [49 / 24, 7 / 6] atol = RNDATOL

    # Test that using the same AbstractRNG results in the same chain
    rng1 = MersenneTwister(42)
    rng2 = MersenneTwister(42)
    samples1 = AbstractMCMC.sample(
        rng1,
        model,
        custom,
        10;
        n_adapts=0,
        initial_params=θ_init,
        progress=false,
        verbose=false,
    )
    samples2 = AbstractMCMC.sample(
        rng2,
        model,
        custom,
        10;
        n_adapts=0,
        initial_params=θ_init,
        progress=false,
        verbose=false,
    )
    @test mapreduce(*, samples1, samples2) do s1, s2
        s1.z.θ == s2.z.θ
    end # Equivalent to using all, check that all samples are equal

    @testset "progress keyword with MCMCThreads (#472)" begin
        options = (n_adapts=0, initial_params=[θ_init, θ_init], verbose=false)
        for progress in (true, false, :perchain, :overall, :none)
            chains = AbstractMCMC.sample(
                rng, model, nuts, MCMCThreads(), 10, 2; progress=progress, options...
            )
            @test length(chains) == 2
        end

        # with a custom callback, each chain gets AbstractMCMC's progress object
        chains = AbstractMCMC.sample(
            rng,
            model,
            nuts,
            MCMCThreads(),
            10,
            2;
            progress=true,
            callback=(args...; kwargs...) -> nothing,
            options...,
        )
        @test length(chains) == 2
    end
end
