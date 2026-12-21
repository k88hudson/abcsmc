# Getting Started

`abcsmc` is a Rust library for Approximate Bayesian Computation via Sequential Monte Carlo (ABC-SMC). You supply a simulation model, prior distributions over its unknown parameters, and a distance function comparing simulated output to observed data. The library handles parallel sampling, importance weighting, perturbation kernel adaptation, tolerance scheduling, live logging, and exact resumption.

## Installation

Add `abcsmc` to your `Cargo.toml`:

```toml
[dependencies]
abcsmc = { git = "https://github.com/k88hudson/abcsmc" }
rand = "0.10"
```

Enable the optional `serde` feature if you want to:

- Deserialize priors from JSON or other Serde formats
- Read `run.jsonl` logs back with `RunLog`
- Resume interrupted runs with `resume_with`, `resume_quantiles_with`, or `resume_adaptive_with`
- Export `posterior.json` files with `Posterior`
- Serialize diagnostic tables from `abcsmc::diagnostics`

```toml
[dependencies]
abcsmc = { git = "https://github.com/k88hudson/abcsmc", features = ["serde"] }
```

## A Complete First Example

Every calibration has three pieces:

1. **Parameters and priors**: declared together with `define_priors!`.
2. **A model**: a type implementing `CalibrationModel`.
3. **A distance**: a closure or `Distance` implementation measuring how far a simulated output is from the observed data.

Here is a self-contained example that calibrates two parameters (`rate` and `count`) of a noisy simulator:

```rust
use abcsmc::{
    CalibrationModel, Priors, define_priors, discrete_uniform_prior,
    distance_fn, run_quantiles, uniform_prior,
};
use rand::{Rng, SeedableRng, rngs::StdRng};

define_priors! {
    pub struct ProductDraw / ProductPriors {
        rate: Real,
        count: Int,
    }
}

struct NoisyProduct;

impl CalibrationModel for NoisyProduct {
    type Draw = ProductDraw;
    type Output = f64;

    fn priors(&self) -> Priors {
        ProductPriors {
            rate: uniform_prior!(a = 0.0, b = 10.0).unwrap(),
            count: discrete_uniform_prior!(a = 1, b = 5).unwrap(),
        }
        .into()
    }

    fn simulate(&self, draw: &ProductDraw, seed: u64) -> f64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let noise = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        draw.rate * draw.count as f64 + noise
    }
}

fn main() {
    let model = NoisyProduct;
    let target = 12.0;
    let distance = distance_fn("Absolute error to 12.0", |output: &f64| {
        (output - target).abs()
    });

    // Generation 0 samples the prior; later generations tighten to the
    // 50th, 20th, and 5th percentiles of generation 0's distances.
    let generations = run_quantiles(&model, &distance, &[0.5, 0.2, 0.05], 1_000);

    let posterior = generations.last().unwrap();
    let posterior_mean_rate: f64 = posterior
        .particles
        .iter()
        .map(|p| p.weight * p.draw().rate)
        .sum();
    println!("Posterior mean rate: {posterior_mean_rate:.3}");
}
```

### Key rules for `simulate`

- **Deterministic given `(draw, seed)`**: always derive your simulator's RNG from the `seed` argument (for example, `StdRng::seed_from_u64(seed)`). Because each particle records its `seed`, any accepted simulation can be replayed identically later.
- **Thread-safe (`Sync`)**: `abcsmc` evaluates proposals in parallel with Rayon. Keep mutable simulation state local to `simulate`.

## Running the Worked Example

This repository includes a full epidemic renewal model calibration in `examples/renewal/`:

- `examples/renewal/renewal.rs`: a standalone stochastic renewal simulator with no dependency on `abcsmc`.
- `examples/renewal/calibration.rs`: priors, multi-series distances, markers, target ranges, and `run_quantiles_with`.
- `examples/renewal/projection.rs`: scenario projections appended to the run log after calibration.

Run it with `plz` (or `cargo`):

```sh
plz renewal
# or: cargo run --release --example renewal
```

This writes `examples/output/runs/renewal/run.jsonl` along with CSV summaries. To inspect the run interactively in your browser, start the viewer:

```sh
plz ui dev
```

Then open `examples/output/runs/renewal/run.jsonl` in the viewer.

## Where to Go Next

- [Models and Priors](/guide/models-and-priors): all supported continuous and discrete prior families, `define_priors!` inheritance with `extends`, and JSON prior configs.
- [Distances and Schedules](/guide/distances-and-schedules): built-in series distances, multi-series scoring, and fixed, quantile, adaptive, and manual schedules.
- [Observing, Viewer, and Resuming](/guide/observing-and-resuming): streaming `run.jsonl`, live visual inspection, and exact run resumption.
- [ABC-SMC Overview](/methodology/abc-smc): the mathematical details of the algorithm, importance weights, kernel adaptation, and diagnostics.
