# AdvancedHMC Changelog

## 0.9.1

  - `sample` with `MCMCThreads()` accepts `progress=:perchain`, `:overall` and `:none`, like AbstractMCMC. Sampling several chains with a custom `callback` no longer fails.

## 0.9.0

  - Drop the MCMCChains extension and with it the MCMCChains dependency: use `chain_type=AbstractMCMC.SamplingOutput` (AbstractMCMC ≥ 5.17) instead of `chain_type=MCMCChains.Chains`. Each draw holds `params`, shared `param_names` and `stats`. For one chain, `Chains(stack(d -> d.params, vec(output.samples); dims=1), first(output.samples).param_names)` gives a `Chains` of the parameters; MCMCChains 8.1 also wraps the output as `SamplingOutputChains(output)` (AbstractMCMC ≥ 5.18), with summaries and plots planned.

## 0.8.8

  - The leapfrog integrator fuses its momentum and position updates into single broadcasts, so each update allocates one vector instead of two. Results are unchanged.

## 0.8.7

  - Uses a fixed 10% jitter proportion for the `:jitteredleapfrog` convenience constructor.

## 0.8.6

  - Adds `RankUpdateEuclideanMetric`, a Gaussian Euclidean metric whose inverse mass matrix
    `M⁻¹ = A + B D Bᵀ` is a low-rank update of a positive definite diagonal matrix.

## 0.8.4

  - Introduces an experimental way to improve the *diagonal* mass matrix adaptation using gradient information (similar to [nutpie](https://github.com/pymc-devs/nutpie)),
    currently to be initialized for a `metric` of type `DiagEuclideanMetric`
    via `mma = AdvancedHMC.NutpieVar(size(metric); var=copy(metric.M⁻¹))`
    until a new interface is introduced in an upcoming breaking release to specify the method of adaptation.

## 0.8.0

  - To make an MCMC transition from phasepoint `z` using trajectory `τ` (or HMCKernel `κ`) under Hamiltonian `h`, use `transition(h, τ, z)` or `transition(rng, h, τ, z)` (if using HMCKernel, use `transition(h, κ, z)` or `transition(rng, h, κ, z)`).
  - The `initial_step_size` in `find_good_stepsize` for heuristic search of a good initial leap-frog step-size can be manually specified, default as `1//10`.
  - The printing interface has been upgraded to a more user-friendly design.

## v0.7.1

  - README has been simplified, and much of its content has been transferred to the documentation: https://turinglang.org/AdvancedHMC.jl/dev/.
  - ADTypes.jl can be used for specifying the AD backend in `Hamiltonian(metric, ℓπ, AutoForwardDiff())`.
  - SimpleUnpack.jl and Requires.jl are removed from the dependency.
  - `find_good_stepsize` now has fewer allocations.

## v0.7.0

  - Type piracies of Base.rand and Base.randn for vectors of RNGs are removed: Replace `rand(rngs::AbstractVector{<:Random.AbstractRNG})` with `map(rand, rngs)`, `randn(rngs::AbstractVector{<:Random.AbstractRNG})` with `map(randn, rngs)`, `rand(rngs::AbstractVector{<:Random.AbstractRNG}, T, n::Int) (for n == length(rngs))` with `map(Base.Fix2(rand, T), rngs)`, and `randn(rngs::AbstractVector{<:Random.AbstractRNG}, T, m::Int, n::Int) (for n == length(rngs))` with eg `reduce(hcat, map(rng -> randn(rng, T, m), rngs))`.
  - Type piracy `Base.isfinite(x::AbstractVecOrMat)` is removed: Switch to `all(isfinite, x)` if you (possibly implicitly) relied on this definition
  - Abstract fields of `NesterovDualAveraging`, `HMCDA`, `SliceTS`, and `MultinomialTS` are made concrete by adding type parameters: Update occurrences of these types (eg. in function signatures) if necessary
  - Definitions of Base.rand for metrics are removed: Use the (internal) `AdvancedHMC.rand_momentum` function if you depend on this functionality and open an issue to further discuss the API

## v0.5.0

Convenience constructors for common samplers changed to:

  - `HMC(leapfrog_stepsize::Real, n_leapfrog::Int)`
  - `NUTS(target_acceptance::Real)`
  - `HMCDA(target_acceptance::Real, integration_time::Real)`

## v0.2.22

Three functions are renamed.

  - `Preconditioner(metric::AbstractMetric)` -> `MassMatrixAdaptor(metric)` and
  - `NesterovDualAveraging(δ, integrator::AbstractIntegrator)` -> `StepSizeAdaptor(δ, integrator)`
  - `find_good_eps` -> `find_good_stepsize`

## v0.2.15

`n_adapts` is no longer needed to construct `StanHMCAdaptor`; the old constructor is deprecated.

## v0.2.8

Two Hamiltonian trajectory sampling methods are renamed to avoid a name clash with Distributions.

  - `Multinomial` -> `MultinomialTS`
  - `Slice` -> `SliceTS`

## v0.2.0

The gradient function passed to `Hamiltonian` is supposed to return a value-gradient tuple now.
