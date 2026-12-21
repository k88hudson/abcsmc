# ABC-SMC Overview

Approximate Bayesian Computation via Sequential Monte Carlo (ABC-SMC) estimates the posterior distribution of a simulation model's parameters without needing a formula for the likelihood. If you can run your model forward to simulate data and measure how close a simulation is to what you observed, you can calibrate it with ABC-SMC.

## Approximate Bayesian Computation

In standard Bayesian inference, you combine a prior distribution $\pi(\theta)$ over your parameters with a likelihood $p(y_{\text{obs}} \mid \theta)$ that tells you how probable the observed data $y_{\text{obs}}$ are under parameters $\theta$:

$$p(\theta \mid y_{\text{obs}}) \propto \pi(\theta)\, p(y_{\text{obs}} \mid \theta)$$

For many mechanistic and stochastic simulators (such as epidemic renewal models, branching processes, or agent-based models), there is no practical formula for $p(y_{\text{obs}} \mid \theta)$ because too many hidden random events could have produced the same observed curve. Running the simulator forward to generate synthetic data $y^*$ is easy, even when scoring the exact probability of $y_{\text{obs}}$ is not.

Approximate Bayesian Computation (ABC) replaces the likelihood formula with simulation and comparison:

1. Draw candidate parameters $\theta^*$ from the prior $\pi(\theta)$.
2. Run the model to simulate data $y^*$ under $\theta^*$.
3. Measure how far $y^*$ is from the real data using a distance function $\rho(y^*, y_{\text{obs}})$.
4. Keep $\theta^*$ if $\rho(y^*, y_{\text{obs}}) \le \varepsilon$ (for a chosen tolerance $\varepsilon \ge 0$), and discard it otherwise.

Parameters that tend to produce simulations close to the observed data pass the check more often, so the accepted draws approximate the Bayesian posterior:

$$p_\varepsilon(\theta \mid y_{\text{obs}}) \propto \pi(\theta)\, P\!\left(\rho(y^*, y_{\text{obs}}) \le \varepsilon \mid \theta\right)$$

The tolerance $\varepsilon$ controls how strict the match must be:

- When $\varepsilon = \infty$, every simulation passes, so the accepted draws simply follow the prior $\pi(\theta)$.
- As $\varepsilon$ gets smaller, the accepted draws focus on parameter values that match the data closely (in the limit $\varepsilon \to 0$, matching $\rho(y^*, y_{\text{obs}}) = 0$).

### Why Simple Rejection Sampling Is Slow

Drawing straight from the prior and keeping only close matches (ABC rejection sampling) works in theory, but it wastes most of its simulations whenever:

- Good parameter values sit in a small part of the prior range.
- The tolerance $\varepsilon$ is tight.
- There are more than a couple of parameters, since guessing all of them right at once from the prior becomes very unlikely.

Sequential Monte Carlo solves this by tightening $\varepsilon$ in stages instead of all at once.

## Sequential Monte Carlo (ABC-SMC)

ABC-SMC (Sisson, Fan, & Tanaka 2007; Toni et al. 2009; Beaumont et al. 2009) bridges the prior and the tight-tolerance posterior through a sequence of $T + 1$ generations with decreasing tolerances:

$$\varepsilon_0 > \varepsilon_1 > \dots > \varepsilon_T$$

Each generation $t$ represents the intermediate posterior $p_{\varepsilon_t}(\theta \mid y_{\text{obs}})$ with a population of $N$ weighted particles $\{(\theta_t^{(i)}, w_t^{(i)})\}_{i=1}^N$ where $\sum_{i=1}^N w_t^{(i)} = 1$.

### Generation 0: Prior Initialization

In `abcsmc` (`initialize` in `src/step.rs`), generation 0 performs ABC rejection sampling from the prior at tolerance $\varepsilon_0$:

1. For each particle slot $i = 1, \dots, N$, repeat (up to `max_attempts_per_proposal`):
   - Draw $\theta^* \sim \pi(\theta)$.
   - Simulate $y^* \sim p(\cdot \mid \theta^*)$ using a deterministic seed $s^*$ and compute $d^* = \rho(y^*, y_{\text{obs}})$.
   - If $d^* \le \varepsilon_0$, accept $\theta_0^{(i)} = \theta^*$ and store $(y^*, d^*, s^*)$.
2. Assign equal weights $w_0^{(i)} = 1 / N$.

Under `run_quantiles` and `run_adaptive`, $\varepsilon_0 = \infty$, so every prior draw is accepted on the first attempt and generation 0 forms an exact unweighted prior sample.

### Later Generations (t ≥ 1): Resample, Perturb, Simulate, Reweight

In each later generation (`step_from` in `src/step.rs`):

1. **Adapt the perturbation kernel**: update the kernel $K_t(\cdot \mid \cdot)$ using generation $t-1$'s particle population $\{\theta_{t-1}^{(j)}\}_{j=1}^N$ (see [Kernels and Adaptation](/methodology/kernels-and-adaptation)).
2. **Generate $N$ accepted particles in parallel**: for each particle slot $i = 1, \dots, N$, repeat until accepted (up to `max_attempts_per_proposal`):
   - **Resample and perturb until in support**: draw an ancestor index $j \in \{1, \dots, N\}$ with probability $w_{t-1}^{(j)}$, perturb $\theta^* \sim K_t(\cdot \mid \theta_{t-1}^{(j)})$, and check $\ln \pi(\theta^*) > -\infty$ (positive prior density). If $\theta^*$ falls outside the prior support, discard it and draw a fresh ancestor before perturbing again. Out-of-support proposals never call `simulate` and are not counted in simulation attempts.
   - **Simulate and test**: simulate $y^* \sim p(\cdot \mid \theta^*)$ under seed $s^*$ and compute $d^* = \rho(y^*, y_{\text{obs}})$. If $d^* \le \varepsilon_t$, accept $\theta_t^{(i)} = \theta^*$.
3. **Compute importance weights**: evaluate each accepted particle's unnormalized log weight and normalize across all $N$ particles.

## Importance Weighting

In generation $t \ge 1$, accepted parameter proposals are not drawn from the prior $\pi(\theta)$. Instead, prior to the acceptance test $\rho(y^*, y_{\text{obs}}) \le \varepsilon_t$, each in-support proposal $\theta^*$ is drawn from the mixture proposal distribution:

$$q_t(\theta^*) = \sum_{j=1}^{N} w_{t-1}^{(j)}\, K_t(\theta^* \mid \theta_{t-1}^{(j)})$$

Because a proposal $\theta^*$ is accepted with probability $P(\rho(y^*, y_{\text{obs}}) \le \varepsilon_t \mid \theta^*)$, the accepted particles follow a distribution proportional to $q_t(\theta^*) P(\rho(y^*, y_{\text{obs}}) \le \varepsilon_t \mid \theta^*)$. To reweight them back to the target $p_{\varepsilon_t}(\theta \mid y_{\text{obs}}) \propto \pi(\theta) P(\rho(y^*, y_{\text{obs}}) \le \varepsilon_t \mid \theta)$, importance sampling multiplies each particle by $\pi(\theta^*) / q_t(\theta^*)$:

$$\tilde{w}_t^{(i)} = \frac{\pi(\theta_t^{(i)})}{\sum_{j=1}^{N} w_{t-1}^{(j)}\, K_t(\theta_t^{(i)} \mid \theta_{t-1}^{(j)})}$$

Normalizing across the $N$ accepted particles gives the final weights:

$$w_t^{(i)} = \frac{\tilde{w}_t^{(i)}}{\sum_{k=1}^{N} \tilde{w}_t^{(k)}}$$

### Numerical Stability in Log Space

When the parameter space has several dimensions or the kernel variance is small, raw densities $\pi(\theta)$ and $K_t(\theta^* \mid \theta_{t-1}^{(j)})$ can underflow `f64` (below $\approx 10^{-308}$), causing `0.0 / 0.0` NaN weights or collapsed particles.

`abcsmc` performs the entire weight calculation in log space:

$$\ln q_t(\theta_t^{(i)}) = \operatorname{logsumexp}_{j=1}^{N}\!\left(\ln w_{t-1}^{(j)} + \ln K_t(\theta_t^{(i)} \mid \theta_{t-1}^{(j)})\right)$$

$$\ln \tilde{w}_t^{(i)} = \ln \pi(\theta_t^{(i)}) - \ln q_t(\theta_t^{(i)})$$

$$w_t^{(i)} = \exp\!\left(\ln \tilde{w}_t^{(i)} - \operatorname{logsumexp}_{k=1}^{N}\!\left(\ln \tilde{w}_t^{(k)}\right)\right)$$

where $\operatorname{logsumexp}(a_1, \dots, a_N) = m + \ln \sum_{k=1}^{N} \exp(a_k - m)$ with $m = \max_k a_k$, avoiding both overflow and underflow.

### Computational Cost

Each generation performs two kinds of work:

1. **Simulations**: $N / \hat{p}_t$ calls to `CalibrationModel::simulate`, where $\hat{p}_t$ is the generation's acceptance ratio.
2. **Weight evaluation**: $O(N^2)$ kernel log-density evaluations across all $(i, j)$ pairs of new and previous particles.

For typical particle counts ($N \in [200, 5000]$) and mechanistic simulators, simulation time dominates the $O(N^2)$ reweighting step. Both simulation and per-particle weight evaluation run in parallel across Rayon worker threads.

## References

`abcsmc` implements the ABC-SMC algorithm of Toni et al. (2009), with factor-of-2 adaptive kernel scaling following Beaumont et al. (2009) and Filippi et al. (2013). See also `pyABC` (Klinger et al. 2018; Schälte et al. 2022) for a related Python framework and discussion of adaptive schedules.

- Beaumont, M. A., Cornuet, J.-M., Marin, J.-M., & Robert, C. P. (2009). Adaptive approximate Bayesian computation. _Biometrika_, 96(4), 983–990.
- Filippi, S., Barnes, C. P., Cornebise, J., & Stumpf, M. P. H. (2013). On optimality of kernels for approximate Bayesian computation using sequential Monte Carlo. _Statistical Applications in Genetics and Molecular Biology_, 12(1), 87–107. https://doi.org/10.1515/sagmb-2012-0069
- Klinger, E., Rickert, D., & Hasenauer, J. (2018). pyABC: distributed, likelihood-free inference. _Bioinformatics_, 34(20), 3591–3593. https://doi.org/10.1093/bioinformatics/bty361
- Schälte, Y., Klinger, E., Alamoudi, E., & Hasenauer, J. (2022). pyABC: Efficient and robust easy-to-use approximate Bayesian computation. _Journal of Open Source Software_, 7(74), 4304. https://doi.org/10.21105/joss.04304
- Sisson, S. A., Fan, Y., & Tanaka, M. M. (2007). Sequential Monte Carlo without likelihoods. _Proceedings of the National Academy of Sciences_, 104(6), 1760–1765. https://doi.org/10.1073/pnas.0607208104
- Toni, T., Welch, D., Strelkowa, N., Ipsen, A., & Stumpf, M. P. H. (2009). Approximate Bayesian computation scheme for parameter inference and model selection in dynamical systems. _Journal of the Royal Society Interface_, 6(31), 187–202. https://doi.org/10.1098/rsif.2008.0172
