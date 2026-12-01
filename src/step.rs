use crate::{
    CalibrationModel, Distance, Draw, Params, Particle, PerturbationKernel, Population, Priors,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, weighted::WeightedIndex};
use rayon::prelude::*;

/// Skipped for unnamed draws (`type Draw = Params`), which have nothing to check against.
fn check_arity<M: CalibrationModel>(priors: &Priors) {
    let names = <M::Draw as Draw>::NAMES;
    assert!(
        names.is_empty() || names.len() == priors.len(),
        "model declares {} parameters {names:?} but priors() supplied {}",
        names.len(),
        priors.len(),
    );
}

pub struct StepOutput<M: CalibrationModel> {
    pub particles: Vec<Particle<M>>,
    /// Simulations run, accepted or not. Out-of-support proposals never reach
    /// the model and are not counted.
    pub n_attempts: u64,
    /// `false` if some slot exhausted `max_attempts_per_proposal`; `particles`
    /// is then partial and unnormalized.
    pub complete: bool,
}

/// Rejection sampling from the prior at `error_threshold`; equal weights.
///
/// Each particle runs on its own `StdRng` seeded from `rng`, in parallel, so
/// results do not depend on the thread count. `on_accept` and `on_reject` are
/// called from worker threads, once per simulation.
pub fn initialize<M>(
    model: &M,
    distance: &(impl Distance<M::Output> + ?Sized),
    error_threshold: f64,
    n_particles: usize,
    rng: &mut impl Rng,
    on_accept: impl Fn(&Params, f64, u64) + Sync,
    on_reject: impl Fn(&Params, &M::Output, f64) + Sync,
) -> StepOutput<M>
where
    M: CalibrationModel + Sync,
    M::Output: Send,
{
    let priors = model.priors();
    check_arity::<M>(&priors);
    let max_attempts = model.max_attempts_per_proposal();
    let seeds: Vec<u64> = (0..n_particles).map(|_| rng.next_u64()).collect();

    let results: Vec<(Option<Particle<M>>, u64)> = seeds
        .into_par_iter()
        .map(|seed| {
            let mut rng = StdRng::seed_from_u64(seed);
            for n_attempts in 1..=max_attempts {
                let params = priors.sample(&mut rng);
                let sim_seed = rng.next_u64();
                let output = model.simulate(&M::Draw::from_values(params.values()), sim_seed);
                let distance = distance.distance(&output);
                if distance <= error_threshold {
                    on_accept(&params, distance, n_attempts);
                    return (
                        Some(Particle {
                            params,
                            output,
                            distance,
                            weight: 1.0 / n_particles as f64,
                            seed: sim_seed,
                        }),
                        n_attempts,
                    );
                }
                on_reject(&params, &output, distance);
            }
            (None, max_attempts)
        })
        .collect();

    let n_attempts = results.iter().map(|(_, attempts)| attempts).sum();
    let complete = results.iter().all(|(particle, _)| particle.is_some());
    let particles = results
        .into_iter()
        .filter_map(|(particle, _)| particle)
        .collect();
    StepOutput {
        particles,
        n_attempts,
        complete,
    }
}

/// One SMC generation: resample by weight, perturb with `kernel`, accept within
/// `error_threshold`, and weight by `prior(θ*) / Σ wⱼ K(θⱼ → θ*)`.
///
/// Out-of-support proposals resample a new ancestor before perturbing again;
/// re-perturbing the same ancestor would bias proposals near the support
/// boundary.
#[allow(clippy::too_many_arguments)]
pub fn step<M>(
    model: &M,
    distance: &(impl Distance<M::Output> + ?Sized),
    error_threshold: f64,
    n_particles: usize,
    previous_particles: &[Particle<M>],
    kernel: &dyn PerturbationKernel,
    rng: &mut impl Rng,
    on_accept: impl Fn(&Params, f64, u64) + Sync,
    on_reject: impl Fn(&Params, &M::Output, f64) + Sync,
) -> StepOutput<M>
where
    M: CalibrationModel + Sync,
    M::Output: Send + Sync,
{
    let previous = Population {
        params: previous_particles
            .iter()
            .map(|p| p.params.clone())
            .collect(),
        weights: previous_particles.iter().map(|p| p.weight).collect(),
    };
    step_from(
        model,
        distance,
        error_threshold,
        n_particles,
        &previous,
        kernel,
        rng,
        on_accept,
        on_reject,
    )
}

/// [`step`] from the previous generation's parameters and weights alone, which
/// is all a generation needs of the one before it.
#[allow(clippy::too_many_arguments)]
pub fn step_from<M>(
    model: &M,
    distance: &(impl Distance<M::Output> + ?Sized),
    error_threshold: f64,
    n_particles: usize,
    previous: &Population,
    kernel: &dyn PerturbationKernel,
    rng: &mut impl Rng,
    on_accept: impl Fn(&Params, f64, u64) + Sync,
    on_reject: impl Fn(&Params, &M::Output, f64) + Sync,
) -> StepOutput<M>
where
    M: CalibrationModel + Sync,
    M::Output: Send + Sync,
{
    let priors = model.priors();
    check_arity::<M>(&priors);
    let max_attempts = model.max_attempts_per_proposal();
    let particle_sampler = WeightedIndex::new(&previous.weights).unwrap();
    let log_previous_weights: Vec<f64> = previous
        .weights
        .iter()
        .map(|&weight| {
            if weight > 0.0 {
                weight.ln()
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();

    let seeds: Vec<u64> = (0..n_particles).map(|_| rng.next_u64()).collect();

    let results: Vec<(Option<Accepted<M>>, u64)> = seeds
        .into_par_iter()
        .map(|seed| {
            let mut rng = StdRng::seed_from_u64(seed);
            for n_attempts in 1..=max_attempts {
                let Some((proposed, proposed_log_prior)) = (0..max_attempts).find_map(|_| {
                    let base = &previous.params[particle_sampler.sample(&mut rng)];
                    let proposed = kernel.perturb(base, &mut rng);
                    let log_density = priors.log_density(&proposed);
                    log_density.is_finite().then_some((proposed, log_density))
                }) else {
                    return (None, n_attempts - 1);
                };

                let sim_seed = rng.next_u64();
                let output = model.simulate(&M::Draw::from_values(proposed.values()), sim_seed);
                let distance = distance.distance(&output);
                if distance <= error_threshold {
                    let log_proposal =
                        log_sum_exp(log_previous_weights.iter().zip(&previous.params).map(
                            |(&log_weight, params)| {
                                log_weight + kernel.log_transition_probability(&proposed, params)
                            },
                        ));
                    let log_weight = if log_proposal.is_finite() {
                        proposed_log_prior - log_proposal
                    } else {
                        f64::NEG_INFINITY
                    };

                    on_accept(&proposed, distance, n_attempts);
                    return (
                        Some(Accepted {
                            particle: Particle {
                                params: proposed,
                                output,
                                distance,
                                weight: log_weight.exp(),
                                seed: sim_seed,
                            },
                            log_weight,
                        }),
                        n_attempts,
                    );
                }
                on_reject(&proposed, &output, distance);
            }
            (None, max_attempts)
        })
        .collect();

    let n_attempts = results.iter().map(|(_, attempts)| attempts).sum();
    let complete = results.iter().all(|(accepted, _)| accepted.is_some());
    let mut accepted: Vec<Accepted<M>> = results
        .into_iter()
        .filter_map(|(accepted, _)| accepted)
        .collect();

    if complete {
        let log_total = log_sum_exp(accepted.iter().map(|entry| entry.log_weight));
        if log_total.is_finite() {
            for entry in &mut accepted {
                entry.particle.weight = (entry.log_weight - log_total).exp();
            }
        }
    }

    let particles = accepted.into_iter().map(|entry| entry.particle).collect();

    StepOutput {
        particles,
        n_attempts,
        complete,
    }
}

struct Accepted<M: CalibrationModel> {
    particle: Particle<M>,
    log_weight: f64,
}

fn log_sum_exp(values: impl Iterator<Item = f64>) -> f64 {
    let mut max = f64::NEG_INFINITY;
    let mut sum = 0.0;
    for value in values {
        if value.is_nan() {
            return f64::NAN;
        }
        if value == f64::NEG_INFINITY {
            continue;
        }
        if value == f64::INFINITY {
            return f64::INFINITY;
        }
        if value > max {
            sum = sum * (max - value).exp() + 1.0;
            max = value;
        } else {
            sum += (value - max).exp();
        }
    }
    if max == f64::NEG_INFINITY {
        f64::NEG_INFINITY
    } else {
        max + sum.ln()
    }
}

pub fn get_ess<M: CalibrationModel>(step_output: &StepOutput<M>) -> f64 {
    1.0 / step_output
        .particles
        .iter()
        .map(|x| x.weight * x.weight)
        .sum::<f64>()
}

pub fn get_perplexity<M: CalibrationModel>(step_output: &StepOutput<M>) -> f64 {
    f64::exp(
        step_output
            .particles
            .iter()
            .map(|x| entropy(x.weight))
            .sum(),
    )
}

fn entropy(p: f64) -> f64 {
    if p == 0. { 0. } else { -p * f64::ln(p) }
}
