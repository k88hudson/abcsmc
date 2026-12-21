# Schedules, Diagnostics, and Seeding

Beyond the core importance-sampling step, practical ABC-SMC depends on how tolerances decrease across generations, how particle health is monitored, and how parallel random number generation stays reproducible.

## Tolerance Schedules

The tolerance sequence $\varepsilon_0 > \varepsilon_1 > \dots > \varepsilon_T$ controls the trade-off between accuracy (smaller $\varepsilon_T$ brings $p_{\varepsilon_T}$ closer to the exact posterior) and computational cost (larger drops between $\varepsilon_{t-1}$ and $\varepsilon_t$ lower acceptance rates and increase weight variance).

### Fixed Schedule (`run`)

With a fixed schedule $[\varepsilon_0, \varepsilon_1, \dots, \varepsilon_T]$, every threshold is specified in advance. Generation 0 performs prior rejection sampling at $\varepsilon_0$. This works well when the scale of $\rho(y, y_{\text{obs}})$ is well understood from prior experience or previous fits of the same model.

### Prior-Quantile Schedule (`run_quantiles`)

With a prior-quantile schedule $[q_1, \dots, q_T]$ ($q_g \in (0, 1]$), generation 0 runs at $\varepsilon_0 = \infty$ to sample the prior's distance distribution. Sorting generation 0's distances as $d_{(1)} \le d_{(2)} \le \dots \le d_{(N)}$, generation $g \ge 1$ sets:

$$\varepsilon_g = d_{(k)}, \qquad k = \operatorname{clamp}\!\left(\lfloor q_g N \rfloor,\; 1,\; N\right)$$

Using the floor $\lfloor q_g N \rfloor$ guarantees the threshold is never looser than the requested quantile. If $q_g N < 1$, `abcsmc` prints a warning and falls back to $d_{(1)}$, since targeting a quantile finer than one particle from generation 0 produces a noisy threshold and risks particle degeneracy.

Prior-quantile schedules are scale-invariant: changing units or swapping `l1` for `mean_absolute_error` requires no manual retuning of tolerances.

### Adaptive Schedule (`run_adaptive`)

An `Adaptive` schedule sets each tolerance from the **immediately preceding generation** rather than from generation 0 alone:

1. Generation 0 runs at $\varepsilon_0 = \infty$.
2. After generation $t - 1$ completes with sorted distances $d_{(1)} \le \dots \le d_{(N)}$, the candidate next tolerance is:
   $$\varepsilon_t = \max\!\left(\text{floor},\; d_{(\operatorname{clamp}(\lfloor q N \rfloor,\, 1,\, N))}\right)$$
3. The run stops after generation $t - 1$ whenever any of four conditions holds:
   - **Floor reached**: $\varepsilon_{t-1} \le \text{floor}$ (the target tolerance has already been completed).
   - **Low acceptance**: $\text{acceptance\_ratio}_{t-1} < \text{min\_acceptance}$ (further tightening would be too expensive).
   - **No decrease**: $\varepsilon_t \ge \varepsilon_{t-1}$ (for example, discrete distances hit a plateau).
   - **Generation cap**: `completed >= max_generations` (where `max_generations` includes generation 0).

Setting `quantile` around $0.5$ (halving the accepted distance quantile each generation) produces steady, well-behaved acceptance ratios across runs whose initial prior distances vary widely.

### Abandonment (`max_attempts_per_proposal`)

For any schedule, if a particle slot exhausts `max_attempts_per_proposal` without finding an in-support proposal or an accepted simulation, `abcsmc` abandons that generation (`generation_abandoned`), discards the incomplete population rather than returning unnormalized partial results, and ends the run with all previously completed generations intact.

## Particle Diagnostics

Every completed generation reports `GenerationStats` to monitor sampling efficiency and weight degeneracy.

### Acceptance Ratio

$$\hat{p}_t = \frac{N}{\text{attempts}_t}$$

Here `attempts_t` counts simulations evaluated by `model.simulate` across all $N$ particle slots in generation $t$ (out-of-support proposals do not run the simulator and are not counted). A steep drop in $\hat{p}_t$ indicates that $\varepsilon_t$ stepped too aggressively relative to $\varepsilon_{t-1}$, that the kernel covariance is poorly aligned with the posterior, or that the model cannot reproduce the observed data within $\varepsilon_t$.

### Effective Sample Size (ESS)

Weight degeneracy occurs when a few particles receive almost all of the importance weight, reducing the effective diversity of the posterior sample. `abcsmc` computes Kish's Effective Sample Size:

$$\text{ESS}_t = \frac{1}{\sum_{i=1}^{N} w_t^{(i)\,2}}$$

- $\text{ESS}_t = N$ when all weights are equal (such as generation 0).
- $\text{ESS}_t \to 1$ when a single particle dominates.
- A healthy SMC generation typically keeps $\text{ESS}_t$ a substantial fraction of $N$ (for example, above $0.5 N$). Persistently low ESS suggests tightening tolerances more gradually or increasing $N$.

### Perplexity

Perplexity is the exponential of the Shannon entropy of the normalized weights:

$$\text{Perplexity}_t = \exp\!\left(-\sum_{i=1}^{N} w_t^{(i)} \ln w_t^{(i)}\right)$$

with the convention $0 \ln 0 = 0$. Like ESS, perplexity ranges from $1$ to $N$ and equals $N$ for uniform weights, while weighting extreme single-particle spikes slightly differently than the sum of squares.

### Posterior Summaries and Weighted KDE

Because particles in generation $t \ge 1$ carry unequal weights $w_t^{(i)}$, marginal summaries should always be weighted:

- **Posterior quantiles and credible intervals (CrIs)**: sort particles by parameter value and take cumulative sums of $w_t^{(i)}$ to compute the posterior median (50th percentile) and central credible intervals (such as 50% and 95% CrIs).
- **Weighted Gaussian KDE (`abcsmc::diagnostics::kde_rows`)**: evaluates a smooth density on a grid shared across generations for each real parameter using Silverman's rule scaled by ESS:
  $$h = 1.06\, \hat{\sigma}_w\, \text{ESS}^{-1/5}, \qquad \hat{\sigma}_w = \sqrt{\sum_{i=1}^{N} w_i (\theta_i - \bar{\theta}_w)^2}, \qquad \bar{\theta}_w = \sum_{i=1}^{N} w_i \theta_i$$
  Using $\text{ESS}$ instead of $N$ widens the bandwidth automatically when weights are uneven, avoiding spurious spikes around high-weight particles.

## Deterministic Parallel Seeding and Exact Reproducibility

Naively sharing an RNG or seeding workers by thread ID makes parallel ABC-SMC results depend on the number of CPU cores and thread scheduling order. `abcsmc` avoids this by binding randomness to particle slots rather than worker threads (`src/sampler.rs`, `src/step.rs`):

1. `Sampler` initializes a single master `StdRng` from `model.rng_seed()`.
2. At the start of each generation, the master RNG draws $N$ sequential `u64` seeds, one per particle slot: `[seed_0, seed_1, ..., seed_{N-1}]`.
3. Rayon distributes the $N$ slots across worker threads. Slot $i$ creates its own `StdRng::seed_from_u64(seed_i)`, performs all ancestor resampling, perturbation, and simulation seeding locally, and returns its accepted `Particle` into slot $i$.
4. Because each generation consumes **exactly $N$ draws** from the master RNG regardless of acceptance rates or thread count:
   - Single-threaded and multi-threaded runs produce bit-for-bit identical generations.
   - Resuming a run after $c$ completed generations (`Sampler::resume` / `resume_*_with`) simply advances the master RNG by $c \cdot N$ calls to `next_u64()`, putting the stream at the exact state an uninterrupted run would have reached.
5. Each accepted `Particle` records the `sim_seed` passed to `model.simulate`. Replaying `model.simulate(&particle.draw(), particle.seed)` reproduces the accepted trajectory identically, and reusing `particle.seed` across counterfactual scenarios implements common random numbers so scenario comparisons isolate intervention effects from simulation noise.
