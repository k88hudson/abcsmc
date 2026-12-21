# Distances and Schedules

In `abcsmc`, a simulation is accepted in generation $t$ when `distance.distance(&output) <= tolerance`. Choosing a good distance function and tolerance schedule determines both what the posterior targets and how efficiently the run converges.

## Defining a Distance

Every driver accepts `&(impl Distance<M::Output> + ?Sized)` (including `&dyn Distance<M::Output>` when selecting a distance at runtime). You can provide a distance in four ways, from simplest to most expressive.

### 1. Plain Closure

Any `Fn(&M::Output) -> f64 + Sync` implements `Distance<M::Output>`:

```rust
let distance = |output: &f64| (output - 5.0).abs();
```

### 2. Described Closure (`distance_fn`)

Use `distance_fn` to attach a human-readable description (printed by `StdoutObserver` and logged in `run.jsonl`), plus optional markers, target ranges, or a calendar:

```rust
use abcsmc::{Calendar, Marker, distance_fn};

let distance = distance_fn("Absolute error to target", |output: &f64| {
    (output - 5.0).abs()
})
.with_markers([Marker::labelled(41.0, "End of fit")])
.with_calendar(Calendar::daily("2026-01-01").unwrap());
```

### 3. Distance to an Observed Series (`distance_to`)

When fitting a single series, `distance_to` stores the observed slice and hands it to your scoring closure. Because logs and the viewer read the exact same observed vector, the plotted target data and the scored data cannot drift apart:

```rust
use abcsmc::{distance, distance_to};

let observed = [0u64, 1, 3, 4, 8, 12];
let metric = distance_to(
    "L1 over the observed days",
    &observed,
    |simulated: &Vec<u64>, obs: &[u64]| {
        distance::l1(&simulated[..obs.len()], obs)
    },
);
```

`distance_to` also supports `.with_markers(...)`, `.with_ranges(...)`, and `.with_calendar(...)`.

### 4. Custom `Distance` Struct

Implement `Distance<O>` directly when fitting multiple named series, composite metrics, or target ranges:

```rust
use abcsmc::{Distance, Marker, Series, distance};

struct SimOutput {
    cases: Vec<u64>,
    hosp: Vec<u64>,
}

struct MultiSeriesDistance {
    observed_cases: Vec<u64>,
    observed_hosp: Vec<u64>,
}

impl Distance<SimOutput> for MultiSeriesDistance {
    fn distance(&self, output: &SimOutput) -> f64 {
        let n = self.observed_cases.len();
        distance::relative_l1(&output.cases[..n], &self.observed_cases)
            + distance::relative_l1(&output.hosp[..n], &self.observed_hosp)
    }

    fn description(&self) -> Option<String> {
        Some("Sum of relative L1 across cases and hospitalizations".into())
    }

    fn observed_series(&self) -> Vec<Series> {
        vec![
            Series::named("Cases", self.observed_cases.iter().map(|&x| x as f64).collect()),
            Series::named("Hospitalizations", self.observed_hosp.iter().map(|&x| x as f64).collect()),
        ]
    }

    fn markers(&self) -> Vec<Marker> {
        vec![Marker::labelled((self.observed_cases.len() - 1) as f64, "Last fitted day")]
    }
}
```

Make sure the names returned by `Distance::observed_series` match the names returned by `CalibrationModel::trajectories` so the viewer pairs each simulated series with its observed data.

::: warning Generation invariance
`Distance::distance` must not depend on the current generation. The ABC-SMC importance weights assume the distance function is fixed across generations while only the tolerance $\varepsilon_t$ changes.
:::

## Built-in Series Distance Helpers

The `abcsmc::distance` module provides numeric helpers that accept slices of any built-in numeric type (`f64`, `f32`, `u64`, `i64`, `usize`, and so on, including mixed types). Slices must have equal length; slice longer simulations down to the fitted window first.

| Function                            | Formula / Behavior                       | Typical Use                                                             |
| ----------------------------------- | ---------------------------------------- | ----------------------------------------------------------------------- |
| `l1(sim, obs)`                      | $\sum_i \|s_i - o_i\|$                   | Pointwise curve shape, robust to single outliers                        |
| `l2(sim, obs)`                      | $\sqrt{\sum_i (s_i - o_i)^2}$            | Euclidean norm, penalizes large pointwise deviations                    |
| `linf(sim, obs)`                    | $\max_i \|s_i - o_i\|$                   | Worst-case deviation at any single point                                |
| `sum_of_squares(sim, obs)`          | $\sum_i (s_i - o_i)^2$                   | Unrooted squared error                                                  |
| `mean_absolute_error(sim, obs)`     | $\frac{1}{n}\sum_i \|s_i - o_i\|$        | Scale-comparable across different window lengths                        |
| `root_mean_squared_error(sim, obs)` | $\sqrt{\frac{1}{n}\sum_i (s_i - o_i)^2}$ | Root mean squared deviation across window lengths                       |
| `total_difference(sim, obs)`        | $\|\sum_i s_i - \sum_i o_i\|$            | Matches overall epidemic/event total, ignoring timing                   |
| `relative_l1(sim, obs)`             | $\text{l1}(s, o) / \|\sum_i o_i\|$       | Unitless error, useful when summing series on different scales          |
| `l1_outside(sim, lower, upper)`     | $\sum_i \max(0, l_i - s_i, s_i - u_i)$   | Fits trajectories inside per-point `[lower, upper]` bands (zero inside) |

When using `l1_outside`, return matching `TargetRange` items from `Distance::ranges` (or `.with_ranges(...)`) so the viewer renders those bands as whiskers over the trajectory plots.

## Choosing a Tolerance Schedule

`abcsmc` offers four ways to drive the tolerance sequence $\varepsilon_0 > \varepsilon_1 > \dots > \varepsilon_T$.

### 1. Fixed Tolerances (`run` / `run_with`)

Use fixed tolerances when you already know the scale of your distance metric and want exact control over every threshold:

```rust
use abcsmc::run;

let generations = run(&model, &distance, &[50.0, 20.0, 8.0, 3.0], 2_000);
```

Generation 0 performs prior rejection sampling at `tolerances[0]`. Each subsequent generation resamples, perturbs, and reweights particles accepted within `tolerances[g]`.

### 2. Prior-Quantile Schedule (`run_quantiles` / `run_quantiles_with`)

When you do not know the numeric scale of a new distance function in advance, specify tolerances as quantiles of the prior's distance distribution:

```rust
use abcsmc::run_quantiles;

let generations = run_quantiles(&model, &distance, &[0.1, 0.05, 0.01, 0.005], 2_000);
```

- Generation 0 samples the unconstrained prior ($\varepsilon_0 = \infty$).
- Generation $g \ge 1$ sets $\varepsilon_g$ to the `quantiles[g - 1]` quantile of generation 0's distances.
- Returns `quantiles.len() + 1` generations (unless a generation cannot be filled within `max_attempts_per_proposal`).

### 3. Adaptive Schedule (`run_adaptive` / `run_adaptive_with`)

Use `Adaptive` when you have a target tolerance `floor` (for example, a known acceptable error scale), but the number of generations needed to reach it varies across runs or datasets:

```rust
use abcsmc::{Adaptive, run_adaptive};

let schedule = Adaptive {
    quantile: 0.5,          // each generation targets the median distance of the previous one
    floor: 1.0,             // stop after completing a generation at or below this tolerance
    min_acceptance: 0.005,  // stop if a generation's acceptance ratio drops below 0.5%
    max_generations: 15,    // hard cap, including generation 0 (prior)
};

let generations = run_adaptive(&model, &distance, schedule, 2_000);
```

After generation 0 (unconstrained prior), each generation's tolerance is set to `max(floor, quantile_of_previous_generation)`. The run stops after completing a generation at the `floor`, after a generation whose acceptance ratio falls below `min_acceptance`, when the tolerance stops decreasing, or at `max_generations`.

### 4. Manual Generation-by-Generation Control (`Sampler`)

For custom stopping logic, early diagnostics, or interactive loops, drive `Sampler` directly:

```rust
use abcsmc::{Sampler, Silent};

let mut sampler = Sampler::start(&model, &distance, 1_000, "Custom loop", 10, &Silent);

// Generation 0: unconstrained prior
let Some(prior) = sampler.next_generation(f64::INFINITY) else {
    return;
};

let mut tol = prior
    .particles
    .iter()
    .map(|p| p.distance)
    .fold(0.0, f64::max);

for _ in 0..5 {
    tol *= 0.5;
    let Some(generation) = sampler.next_generation(tol) else {
        break;
    };
    if generation.stats.acceptance_ratio < 0.01 {
        break;
    }
}

let generations = sampler.finish();
```

Every `run*` function in `abcsmc` is implemented directly on top of `Sampler`.
