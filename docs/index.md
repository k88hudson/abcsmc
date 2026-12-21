---
layout: home

hero:
  name: abcsmc
  text: Approximate Bayesian Computation in Rust
  tagline: A parallel, deterministic ABC-SMC engine for calibrating stochastic and mechanistic simulation models.
  actions:
    - theme: brand
      text: User Guide
      link: /guide/getting-started
    - theme: alt
      text: Algorithm & Methodology
      link: /methodology/abc-smc

features:
  - title: Typed priors and models
    details: Declare continuous and discrete parameters together with define_priors! so parameter layouts, prior types, and simulation structs stay aligned at compile time.
  - title: Flexible tolerance schedules
    details: Run fixed tolerances, prior-quantile schedules, adaptive schedules with stopping criteria, or drive generations manually with Sampler.
  - title: Reproducible parallelism
    details: Every particle runs on its own seeded StdRng across Rayon worker threads, making results independent of thread count and resumable bit-for-bit from a run log.
  - title: Live monitoring and projections
    details: Stream events to run.jsonl for the web viewer, resume interrupted runs, append scenario projections and held-out comparisons, or compile directly to WebAssembly.
---
