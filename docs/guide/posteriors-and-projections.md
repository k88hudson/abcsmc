# Posteriors, Projections, and Kernels

Once a calibration completes, you can summarize the weighted posterior, run counterfactual or forward scenario projections, export `posterior.json` for external front ends, customize perturbation kernels, or compile the sampler to WebAssembly.

## Working with Posterior Particles

Each `Generation<M>` holds `particles: Vec<Particle<M>>` and `stats: GenerationStats`. Every `Particle<M>` contains:

- `weight`: normalized importance weight ($\sum_i w_i = 1$)
- `distance`: evaluated distance to the data
- `seed`: the exact `u64` simulation seed that produced `output`
- `output`: the retained `M::Output`
- `draw()`: converts positional `params` into your typed `M::Draw`

### Weighted Summaries and Resampling

Always incorporate `particle.weight` when computing posterior summaries directly from `generation.particles`. Alternatively, draw an equally weighted posterior sample with `Generation::resample` (also available on `LoggedGeneration::resample`):

```rust
use rand::{SeedableRng, rngs::StdRng};

let posterior = generations.last().unwrap();

// Weighted posterior mean
let mean_r0: f64 = posterior
    .particles
    .iter()
    .map(|p| p.weight * p.draw().r0)
    .sum();

// Equally weighted sample of 500 draws for downstream simulation or quantile summaries
let mut rng = StdRng::seed_from_u64(42);
let sample = posterior.resample(500, &mut rng);
```

## Diagnostic Tables (`abcsmc::diagnostics`)

The `diagnostics` module converts a slice of `Generation<M>` into long-format structs ready for CSV/JSON export (they derive `serde::Serialize` when the `serde` feature is enabled):

- `generation_rows(&generations) -> Vec<GenerationStats>`: tolerance, acceptance ratio, ESS, perplexity, and duration per generation.
- `param_rows(&generations) -> Vec<ParamRow>`: every `(generation, param, particle, value, weight)`.
- `histogram_rows(&generations, bins) -> Vec<HistogramRow>`: weighted histogram bars with shared bin edges across generations (integer parameters get one bin per integer value).
- `kde_rows(&generations, grid_points) -> Vec<KdeRow>`: weighted Gaussian KDE curves for real parameters on a shared grid, using Silverman's rule with weighted standard deviation and ESS.
- `trajectory_rows(&generations, max_per_generation, extract) -> Vec<TrajectoryRow>`: evenly strided sample of simulated series per generation.

## Scenario Projections and Held-Out Comparisons

After calibration, you can simulate posterior particles forward under alternative scenarios and append them to `run.jsonl` for the viewer's **Projections** tab.

Reusing each particle's `seed` pairs scenarios by their common random numbers, so differences between scenarios reflect the intervention rather than Monte Carlo noise:

```rust
use abcsmc::{
    CalibrationModel, Comparison, ProjectedTrajectory, Projection, Series,
};
use rand::{SeedableRng, rngs::StdRng};

let mut rng = StdRng::seed_from_u64(model.rng_seed());
let sample = posterior.resample(200, &mut rng);
let weight = 1.0 / sample.len() as f64;

let trajectories = sample
    .iter()
    .map(|particle| {
        let mut draw = particle.draw();
        draw.r0 *= 0.9; // counterfactual parameter change
        let output = scenario_model.simulate(&draw, particle.seed);
        ProjectedTrajectory {
            weight,
            series: scenario_model.trajectories(&output),
        }
    })
    .collect();

Projection {
    label: "Counterfactual: r0 -10%".into(),
    trajectories,
}
.append_to(&log_path)?;
```

To compare projections against observations held out of the calibration window, append a `Comparison` (use `f64::NAN` for indices inside the fitted window so only the held-out stretch is drawn):

```rust
Comparison {
    label: "Held-out data".into(),
    series: vec![Series::named("Symptomatic incidence", held_out_values)],
}
.append_to(&log_path)?;
```

Appending another `Projection` or `Comparison` with the same `label` replaces the earlier one in the viewer and `RunLog`.

## Exporting `posterior.json`

With the `serde` feature enabled, `Posterior` packages the final generation's draws, weights, distances, seeds, observed series, and calendar into a compact `posterior.json` file alongside `run.jsonl`:

```rust
use std::path::Path;
use abcsmc::{Posterior, RunLog};
use serde_json::json;

let log_path = Path::new("output/runs/my-run/run.jsonl");
let log = RunLog::read(log_path)?;
let posterior = Posterior::of(&log)
    .unwrap()
    .with_documents(0, |params| {
        json!({
            "r0": params.real(0),
            "initial_infections": params.int(1),
            "population": 10_000,
        })
    });

posterior.write_beside(log_path)?;
```

When `with_documents` is provided, `abcsmc` stores one full representative JSON document plus a compact diff (`paths`, `reference`, `values`) of every numeric field that varies across particles. A front end can apply any particle's values onto the reference document while preserving any user-edited overrides on other fields.

## Custom Kernels and Variance Adapters

The default kernel (`default_kernel`) combines a `MultivariateNormalKernel` over all `Real` parameters with a `DiscreteUniformKernel` ($\pm 1$) for each `Int` parameter. The default adapter (`default_adapter`) updates both before each generation $t \ge 1$.

Override `perturbation_kernel` and `variance_adapter` on `CalibrationModel` when you need different proposal geometry (for example, fixed step sizes or independent componentwise kernels):

```rust
use abcsmc::{
    AdaptIdentityVariance, CalibrationModel, DiscreteUniformKernel,
    IndependentKernels, NormalKernel, PerturbationKernel, UniformKernel,
    VarianceAdapter,
};

impl CalibrationModel for MyModel {
    // ...

    fn perturbation_kernel(&self) -> Box<dyn PerturbationKernel> {
        Box::new(IndependentKernels::new(vec![
            Box::new(NormalKernel::new(0, 0.25)),
            Box::new(UniformKernel::new(1, 1.0)),
            Box::new(DiscreteUniformKernel::new(2, 2)),
        ]))
    }

    fn variance_adapter(&self) -> Box<dyn VarianceAdapter> {
        Box::new(AdaptIdentityVariance)
    }
}
```

Available kernels:

- `MultivariateNormalKernel::new(param_indices)` / `with_covariance(param_indices, cov)`
- `NormalKernel::new(param_index, std_dev)`
- `UniformKernel::new(param_index, width)`
- `DiscreteUniformKernel::new(param_index, half_width)`
- `IndependentKernels::new(vec![...])`

Available adapters:

- `AdaptMultivariateNormalVariance`: sets covariance to twice the sample covariance, with automatic diagonal jitter if singular.
- `AdaptNormalVariance`: sets `std_dev = sqrt(2 * population_var)`.
- `AdaptUniformVariance`: sets `width = 2 * sqrt(2 * population_var)`.
- `AdaptDiscreteUniformVariance`: sets `half_width = max(1, round(sqrt(2 * population_var)))` for every discrete kernel.
- `AdaptIdentityVariance`: leaves kernel parameters unchanged.
- `IndependentAdapters::new(vec![...])`: runs multiple adapters in sequence.

::: tip Note on `IndependentKernels` adaptation
`AdaptNormalVariance`, `AdaptUniformVariance`, and `AdaptMultivariateNormalVariance` adapt either a standalone kernel of that type or the **first** matching child inside an `IndependentKernels`. `AdaptDiscreteUniformVariance` adapts **every** `DiscreteUniformKernel` child. If you use multiple `NormalKernel` or `UniformKernel` children and want all of them adapted, implement a small custom `VarianceAdapter` or use a single `MultivariateNormalKernel` over the real parameters.
:::

## Compiling to WebAssembly

`abcsmc` compiles directly to `wasm32-unknown-unknown` with no JavaScript host imports:

- RNG uses seeded `StdRng` only (no OS entropy / `getrandom`).
- `indicatif` is excluded on `wasm32`, and wall-clock timers return `0.0` seconds.
- Use `Silent` (or a custom observer) and `run*` / `Sampler` inside exported `extern "C"` or `wasm-bindgen` functions.

Verify WebAssembly compatibility locally with:

```sh
plz wasm
```

See `examples/wasm_smoke.rs` and `tests/wasm_smoke.mjs` for a minimal working example.
