# Models and Priors

`abcsmc` separates the **model** (priors and simulation) from the **distance** (how outputs are compared to data). That lets you reuse the same `CalibrationModel` across different target datasets, summary statistics, or projection scenarios.

## Declaring Parameters with `define_priors!`

Internally, the engine stores each particle's parameter vector as a positional `Params` list of `Value::Real(f64)` and `Value::Int(i64)`. Rather than indexing into `Params` manually, use `define_priors!` to generate two aligned structs from a single declaration:

- A **draw struct** (`f64` for `Real`, `i64` for `Int`) passed into `simulate`.
- A **priors struct** (`RealPrior` for `Real`, `IntPrior` for `Int`) that converts into `Priors`.

```rust
use abcsmc::{Priors, define_priors, discrete_uniform_prior, exponential_prior};

define_priors! {
    /// Calibrated parameters for the renewal fit.
    pub struct RenewalDraw / RenewalPriors {
        /// Basic reproduction number.
        r0: Real,
        /// Initial infections seeding the outbreak.
        initial_infections: Int,
    }
}

let priors: Priors = RenewalPriors {
    r0: exponential_prior!(rate = 1.0).unwrap(),
    initial_infections: discrete_uniform_prior!(a = 1, b = 4).unwrap(),
}
.into();
```

Because `RenewalPriors` is an ordinary Rust struct:

- Omitting a prior is a compile-time error.
- Assigning a continuous prior to an `Int` field (or vice versa) is a type error.
- Parameter names are automatically exposed via `Draw::NAMES` to `JsonlObserver`, `RunLog`, `Posterior`, and `diagnostics`.

Fixed model parameters do not belong in `define_priors!`. Store them as fields on your model struct and combine them with `draw` inside `simulate`.

### Extending an Existing Parameter Set

When building model variants that calibrate all parameters of a base model plus extra ones, use `extends`:

```rust
use abcsmc::{Draw, Priors, define_priors, exponential_prior, uniform_prior};

define_priors! {
    pub struct BaseDraw / BasePriors {
        r0: Real,
    }
}

define_priors! {
    /// Base model plus a fitted transmission change.
    pub struct ChangeDraw / ChangePriors extends BaseDraw / BasePriors {
        multiplier: Real,
        change_day: Real,
    }
}

let priors: Priors = ChangePriors {
    base: BasePriors {
        r0: exponential_prior!(rate = 1.0).unwrap(),
    },
    multiplier: uniform_prior!(a = 0.0, b = 1.0).unwrap(),
    change_day: uniform_prior!(a = 0.0, b = 30.0).unwrap(),
}
.into();

assert_eq!(ChangeDraw::NAMES, ["r0", "multiplier", "change_day"]);
```

Inside `simulate`, access the base fields via `draw.base.r0` and the added fields directly via `draw.multiplier` and `draw.change_day`.

### Positional Escape Hatch (`Params`)

If your parameter set is constructed dynamically at runtime (for example, loaded from a configuration file), set `type Draw = Params` on `CalibrationModel` and build `Priors` by chaining `.push(...)`:

```rust
use abcsmc::{CalibrationModel, IntPrior, Params, Priors, RealPrior};

struct DynamicModel {
    priors: Priors,
}

impl CalibrationModel for DynamicModel {
    type Draw = Params;
    type Output = f64;

    fn priors(&self) -> Priors {
        self.priors.clone()
    }

    fn simulate(&self, params: &Params, _seed: u64) -> f64 {
        let rate = params.real(0);
        let count = params.int(1);
        rate * count as f64
    }
}

let model = DynamicModel {
    priors: Priors::new()
        .push(RealPrior::uniform(0.0, 10.0).unwrap())
        .push(IntPrior::discrete_uniform(1, 5).unwrap()),
};
```

Unnamed parameters appear as `param_0`, `param_1`, and so on in logs and diagnostic tables.

## Supported Prior Distributions

All prior constructors return `Result<Self, PriorError>` and validate their parameters on construction. Sampling is backed by `rand_distr` and densities by `statrs`, built from the same validated parameters so sampling and density evaluation always agree.

Where a distribution has multiple common parameterizations, `abcsmc` provides explicit constructors and named-argument macros so parameter meanings are never ambiguous.

### Continuous Priors (`RealPrior`)

| Family      | Macro                                                    | Constructor                                     | Notes                                            |
| ----------- | -------------------------------------------------------- | ----------------------------------------------- | ------------------------------------------------ |
| Uniform     | `uniform_prior!(a = .., b = ..)`                         | `RealPrior::uniform(a, b)`                      | Support $[a, b)$                                 |
| Normal      | `normal_prior!(mean = .., std_dev = ..)`                 | `RealPrior::normal(mean, std_dev)`              | Support $(-\infty, \infty)$                      |
| Exponential | `exponential_prior!(rate = ..)`                          | `RealPrior::exponential_rate(rate)`             | Mean $1 / \text{rate}$                           |
| Exponential | `exponential_prior!(scale = ..)`                         | `RealPrior::exponential_scale(scale)`           | Mean $\text{scale}$                              |
| Log-Normal  | `log_normal_prior!(mu = .., sigma = ..)`                 | `RealPrior::log_normal(mu, sigma)`              | $\ln(x) \sim \mathcal{N}(\mu, \sigma^2)$         |
| Gamma       | `gamma_prior!(shape = .., scale = ..)`                   | `RealPrior::gamma_shape_scale(shape, scale)`    | Mean $\text{shape} \cdot \text{scale}$           |
| Gamma       | `gamma_prior!(shape = .., rate = ..)`                    | `RealPrior::gamma_shape_rate(shape, rate)`      | Mean $\text{shape} / \text{rate}$                |
| Gamma       | `gamma_prior!(mean = .., shape = ..)`                    | `RealPrior::gamma_mean_shape(mean, shape)`      | Scale $\text{mean} / \text{shape}$               |
| Weibull     | `weibull_prior!(shape = .., scale = ..)`                 | `RealPrior::weibull(shape, scale)`              | Support $[0, \infty)$                            |
| Beta        | `beta_prior!(alpha = .., beta = ..)`                     | `RealPrior::beta(alpha, beta)`                  | Support $[0, 1]$                                 |
| Scaled Beta | `beta_prior!(alpha = .., beta = .., min = .., max = ..)` | `RealPrior::scaled_beta(alpha, beta, min, max)` | Shifted and scaled to $[\text{min}, \text{max}]$ |

### Discrete Priors (`IntPrior`)

| Family            | Macro                                         | Constructor                                            | Notes                                                          |
| ----------------- | --------------------------------------------- | ------------------------------------------------------ | -------------------------------------------------------------- |
| Discrete Uniform  | `discrete_uniform_prior!(a = .., b = ..)`     | `IntPrior::discrete_uniform(a, b)`                     | Inclusive integer range $[a, b]$                               |
| Poisson           | `poisson_prior!(lambda = ..)`                 | `IntPrior::poisson(lambda)`                            | Support $\{0, 1, 2, \dots\}$                                   |
| Binomial          | `binomial_prior!(n = .., p = ..)`             | `IntPrior::binomial(n, p)`                             | `n: u64` trials, success probability `p`                       |
| Negative Binomial | `negative_binomial_prior!(r = .., p = ..)`    | `IntPrior::negative_binomial_r_p(r, p)`                | Failures before $r$ successes; $p \in (0, 1)$, mean $r(1-p)/p$ |
| Negative Binomial | `negative_binomial_prior!(mean = .., k = ..)` | `IntPrior::negative_binomial_mean_dispersion(mean, k)` | Variance $\text{mean} + \text{mean}^2 / k$                     |

### Declaring Priors in JSON (`serde` feature)

With the `serde` feature enabled, `RealPrior`, `IntPrior`, `ParamPrior`, and `Priors` serialize and deserialize as type-tagged JSON documents. Each prior preserves the parameterization it was declared with:

```json
[
  { "type": "Uniform", "a": 0.5, "b": 3.0 },
  { "type": "Gamma", "mean": 4.0, "shape": 2.0 },
  { "type": "Beta", "alpha": 2.0, "beta": 5.0, "min": 0.1, "max": 0.9 },
  { "type": "DiscreteUniform", "a": 1, "b": 10 },
  { "type": "NegativeBinomial", "mean": 6.0, "k": 3.0 }
]
```

For `Beta`, `min` and `max` are optional when deserializing and default to `[0.0, 1.0]`. For families with multiple parameterizations (`Exponential`, `Gamma`, `NegativeBinomial`), supply exactly one parameterization.

## Implementing `CalibrationModel`

Only two types and two methods are required on `CalibrationModel`:

```rust
pub trait CalibrationModel {
    type Draw: Draw;
    type Output;

    fn priors(&self) -> Priors;
    fn simulate(&self, draw: &Self::Draw, seed: u64) -> Self::Output;

    // Optional hooks with defaults below
}
```

### Optional Engine Hooks

- `rng_seed(&self) -> u64`: master seed for the run (default `8675309`). Every generation derives deterministic per-particle seeds from this stream.
- `max_attempts_per_proposal(&self) -> u64`: upper bound on both finding an in-support perturbed proposal and finding an accepted simulation per particle slot (default `i32::MAX as u64`). Lowering this prevents a run from hanging if a tolerance is unreachable.
- `perturbation_kernel(&self) -> Box<dyn PerturbationKernel>`: defaults to a `MultivariateNormalKernel` over all `Real` parameters combined with a `DiscreteUniformKernel` ($\pm 1$ walk) per `Int` parameter.
- `variance_adapter(&self) -> Box<dyn VarianceAdapter>`: defaults to adapting the multivariate normal covariance and every discrete walk half-width before each generation.

### Optional Viewer and Logging Hooks

These hooks are never used by the sampler itself. They attach series, markers, and calendar dates to `run.jsonl` so the viewer and downstream analysis tools can plot simulated trajectories alongside observed data:

- `trajectory(&self, output: &Self::Output) -> Option<Vec<f64>>`: return a single unnamed series.
- `trajectories(&self, output: &Self::Output) -> Vec<Series>`: return multiple named series (for example, daily and cumulative incidence) in a fixed order. Each series is paired with the distance's observed series of the same name.
- `markers(&self) -> Vec<Marker>`: x-axis positions relevant to the model (such as when an intervention starts).
- `calendar(&self) -> Option<Calendar>`: maps index `i` of every series to `start + i * step_days` days, used if the distance does not specify a calendar.
