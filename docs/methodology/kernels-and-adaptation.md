# Kernels and Adaptation

The perturbation kernel $K_t(\theta^* \mid \theta)$ governs how generation $t$ proposes new parameter vectors from generation $t-1$'s particles. A well-scaled kernel keeps acceptance rates high without trapping particles in isolated modes or inflating weight variance.

## Default Mixed-Type Kernel

Most real simulation models mix continuous parameters (rates, probabilities, reproduction numbers) with discrete integer parameters (initial case counts, delays in days). `default_kernel` (`src/kernel.rs`) partitions parameters by kind and builds an `IndependentKernels` composite:

1. **Continuous parameters (`Real`)**: a single `MultivariateNormalKernel` jointly perturbing all real parameters:
   $$\theta^*_{\text{real}} \mid \theta_{\text{real}} \sim \mathcal{N}(\theta_{\text{real}}, \Sigma_t)$$
2. **Discrete parameters (`Int`)**: one `DiscreteUniformKernel` per integer parameter, performing a symmetric integer random walk on $[-h_t, h_t]$ (including $0$):
   $$K_{\text{disc}}(k^* \mid k) = \begin{cases} \dfrac{1}{2 h_t + 1} & \text{if } |k^* - k| \le h_t \\ 0 & \text{otherwise} \end{cases}$$

Because the components act on disjoint parameter indices, the joint transition density factorizes as a product (a sum in log space):

$$\ln K_t(\theta^* \mid \theta) = \ln K_{\text{MVN}}(\theta^*_{\text{real}} \mid \theta_{\text{real}}) + \sum_{m \in \text{Int}} \ln K_{\text{disc}, m}(\theta^*_m \mid \theta_m)$$

### Multivariate vs. Componentwise Proposals

In mechanistic models, calibrated parameters are frequently correlated in the posterior (for example, a higher $R_0$ paired with fewer initial infections, or a faster growth rate paired with a longer generation interval).

An independent componentwise kernel (`NormalKernel` or `UniformKernel` per parameter) proposes along coordinate axes, so most steps move off the posterior ridge and get rejected. A `MultivariateNormalKernel` aligns proposals with the empirical covariance structure of the previous generation, maintaining substantially higher acceptance rates along correlated ridges.

Internally, `MultivariateNormalKernel` computes the lower-triangular Cholesky factor $L$ ($\Sigma_t = L L^\top$) once per generation and caches:

- $L$, for sampling $\theta^* = \theta + L z$ with $z \sim \mathcal{N}(0, I_d)$
- The precision matrix $\Sigma_t^{-1} = L^{-\top} L^{-1}$, obtained by forward substitution on unit basis vectors
- The log normalizer $-\frac{d}{2}\ln(2\pi) - \sum_{k=1}^d \ln L_{kk}$

Each log transition evaluation is then a direct quadratic form with no per-particle matrix factorization:

$$\ln K_{\text{MVN}}(\theta^* \mid \theta) = -\frac{d}{2}\ln(2\pi) - \sum_{k=1}^d \ln L_{kk} - \frac{1}{2}(\theta^* - \theta)^\top \Sigma_t^{-1}(\theta^* - \theta)$$

## Variance Adaptation

Beaumont et al. (2009) (for componentwise Gaussian kernels) and Filippi et al. (2013) (for multivariate Gaussian kernels) derived an optimal proposal covariance by minimizing an upper bound on the Kullback-Leibler divergence $\operatorname{KL}(p_{t-1} \| q_t)$ obtained via Jensen's inequality. For two independent draws $\theta, \theta'$ from a population with covariance $C$, the difference $\theta - \theta'$ has covariance $2C$, so minimizing $-\mathbb{E}[\ln K_\Sigma(\theta \mid \theta')]$ gives $\Sigma_t = 2C$.

While Beaumont et al. (2009) and Filippi et al. (2013) use the weighted empirical variance or covariance of the previous generation, `abcsmc`'s built-in adapters (`src/variance_adapter.rs`) follow the same factor-of-2 scaling using the **unweighted** empirical spread of the previous generation's accepted parameters:

| Adapter                           | Target Kernel                 | Update Rule                                                                                                         |
| --------------------------------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `AdaptMultivariateNormalVariance` | `MultivariateNormalKernel`    | $\Sigma_t = 2\, S_{t-1}$, where $S_{t-1}$ is the sample covariance (divisor $N - 1$)                                |
| `AdaptNormalVariance`             | `NormalKernel`                | $\sigma_t = \sqrt{2\, \text{Var}_{\text{pop}}(\theta_{t-1})}$ (divisor $N$)                                         |
| `AdaptUniformVariance`            | `UniformKernel`               | $w_t = 2\sqrt{2\, \text{Var}_{\text{pop}}(\theta_{t-1})}$ (half-width $\sqrt{2\,\text{Var}_{\text{pop}}}$)          |
| `AdaptDiscreteUniformVariance`    | Every `DiscreteUniformKernel` | $h_t = \max\!\left(1,\; \operatorname{round}\!\left(\sqrt{2\, \text{Var}_{\text{pop}}(\theta_{t-1})}\right)\right)$ |
| `AdaptIdentityVariance`           | Any kernel                    | No change (fixed kernel scale)                                                                                      |

For `AdaptDiscreteUniformVariance`, clamping $h_t \ge 1$ ensures discrete parameters can still move by $\pm 1$ even if the population temporarily concentrates on a single integer value, while allowing wide integer priors (for example, $[0, 1000]$) to take large steps in early generations and narrow automatically as the posterior tightens.

### Regularizing Singular or Rank-Deficient Covariances

If two continuous parameters become nearly collinear, or if a parameter collapses onto a constant value, the empirical covariance matrix $2 S_{t-1}$ is singular or indefinite and Cholesky factorization fails.

`AdaptMultivariateNormalVariance` handles this automatically without failing the run:

1. Attempt Cholesky factorization of $\Sigma = 2 S_{t-1}$.
2. If it fails, compute a scale $\bar{d} = \frac{1}{d}\sum_{k=1}^d |\Sigma_{kk}|$ (falling back to $1.0$ if non-positive or non-finite) and add diagonal jitter $\lambda I$, starting at $\lambda = 10^{-9}\bar{d}$ and multiplying $\lambda$ by $10$ for up to 16 attempts until $\Sigma + \lambda I$ is positive definite.
3. If the population has fewer than 2 particles (or regularization still fails) and the kernel has never had a covariance set, fall back to the identity matrix $I_d$.

Similarly, `AdaptNormalVariance` and `AdaptUniformVariance` keep their previous scale rather than setting a zero width if the population variance is zero.

### Lazy Adaptation

`Sampler` adapts the kernel immediately before running generation $t \ge 1$, rather than right after generation $t - 1$ finishes. As a result, the final generation of a run never runs unnecessary adaptation, and resuming a run from a `Population` runs the exact same adaptation step before the next generation.

## Boundary Handling Without Bias

Many priors have bounded support, such as `Uniform(a, b)`, `Beta`, `Exponential` ($x \ge 0$), or `DiscreteUniform(a, b)`. A Gaussian or uniform perturbation around a particle near the boundary will frequently propose values $\theta^*$ with $\pi(\theta^*) = 0$.

In `step_from` (`src/step.rs`), when $\ln \pi(\theta^*) = -\infty$, **the sampler resamples a fresh ancestor $\theta_{t-1}^{(j)}$ from the previous generation before perturbing again**, rather than re-perturbing the same ancestor until it lands inside support.

To see the difference mathematically:

- **Re-perturbing the same ancestor** draws from a truncated kernel $K_t^{\text{trunc}}(\theta^* \mid \theta_{t-1}^{(j)}) = K_t(\theta^* \mid \theta_{t-1}^{(j)}) / Z(\theta_{t-1}^{(j)})$, where $Z(\theta_{t-1}^{(j)}) = \int_{\text{supp}(\pi)} K_t(\theta \mid \theta_{t-1}^{(j)})\, d\theta$ depends on how close ancestor $j$ sits to the boundary. Evaluating the importance weight denominator with the untruncated $K_t$ omits $Z(\theta_{t-1}^{(j)})$ and distorts the posterior near boundaries.
- **Resampling a fresh ancestor on every out-of-support draw** is exact rejection sampling from the truncated mixture proposal:
  $$q_t^{\text{supp}}(\theta^*) = \frac{1}{Z_t} \sum_{j=1}^{N} w_{t-1}^{(j)}\, K_t(\theta^* \mid \theta_{t-1}^{(j)}), \qquad \theta^* \in \operatorname{supp}(\pi)$$
  where the normalizing constant $Z_t = \int_{\text{supp}(\pi)} q_t(\theta)\, d\theta$ is a single scalar shared by every accepted particle $\theta_t^{(i)}$. Because $Z_t$ does not depend on $i$, it cancels out identically when the weights $w_t^{(i)} = \tilde{w}_t^{(i)} / \sum_k \tilde{w}_t^{(k)}$ are normalized.
