# Observing, Viewer, and Resuming

Long calibrations benefit from live visibility and safe recovery if a job is interrupted or needs extra generations. `abcsmc` handles both through its `RunObserver` trait and line-delimited JSON event logs (`run.jsonl`).

## Observers

Every driver has a `_with` variant (`run_with`, `run_quantiles_with`, `run_adaptive_with`) that takes a run description and an `&impl RunObserver<M>`.

Built-in observers:

- `StdoutObserver::new()`: prints generation headers, a terminal progress bar (disabled automatically on WebAssembly), acceptance ratio, ESS, perplexity, and wall-clock duration. This is the default for `run`, `run_quantiles`, and `run_adaptive`.
- `Silent`: no-op observer, useful for tests, benchmarks, or WebAssembly exports.
- `JsonlObserver`: writes structured JSON events to `<runs_dir>/<run_id>/run.jsonl`, flushing after every line so a viewer can follow a running job in real time.

Pair any two observers with a tuple:

```rust
use std::time::Duration;
use abcsmc::{JsonlObserver, StdoutObserver, run_quantiles_with};

let log = JsonlObserver::timestamped("output/runs")
    .unwrap()
    .max_trajectories(200)
    .max_rejected(200)
    .flush_every(Duration::from_millis(100));

let generations = run_quantiles_with(
    &model,
    &distance,
    &[0.1, 0.05, 0.01],
    2_000,
    "Baseline calibration",
    &(StdoutObserver::new(), log),
);
```

Use `JsonlObserver::create(runs_dir, "my-run-id")` for a fixed run directory name, or `JsonlObserver::timestamped(runs_dir)` for a UTC timestamp (`YYYYMMDD-HHMMSS`).

### Custom Observers

Implement `RunObserver<M>` when you want to emit metrics to your own telemetry or UI. Every method has a no-op default:

- `run_started`, `run_resumed`, `run_finished`
- `generation_started`, `generation_completed`, `generation_abandoned`
- `particle_accepted`, `particle_rejected` (called from Rayon worker threads while a generation is filling; keep these fast and thread-safe)

## Using the Live Run Viewer

The repository includes a static web viewer in `viewer/` that reads `run.jsonl` directly in the browser without a backend server.

Start it locally with:

```sh
plz ui dev
```

In Chromium-based browsers, clicking **Open run.jsonl** (or dropping the file onto the page) uses the File System Access API to tail the file every second while a calibration is still running. In other browsers, dropping or selecting `run.jsonl` performs a one-shot read.

To get the most out of the viewer:

1. **Simulated trajectories**: implement `CalibrationModel::trajectory` (single series) or `CalibrationModel::trajectories` (multiple named `Series`).
2. **Observed data**: use `distance_to` or implement `Distance::observed` / `Distance::observed_series` with matching series names.
3. **Annotations**: attach vertical `Marker` lines, `TargetRange` whiskers, and a `Calendar` so x-axis indices display as dates:

```rust
use abcsmc::{Calendar, Marker, TargetRange};

let calendar = Calendar::daily("2026-03-01").unwrap();
let markers = vec![Marker::labelled(41.0, "Last fitted day")];
let ranges = vec![
    TargetRange::on("Symptomatic incidence", 14.0, 20.0, 25.0).with_value(22.0),
];
```

You can also append or update annotations on an existing `run.jsonl` after the run finishes using `append_markers`, `append_ranges`, and `append_calendar` (no `serde` feature required).

## Resuming and Extending Runs

With the `serde` feature enabled, you can read an interrupted or completed `run.jsonl` back into memory with `RunLog::read` and continue the calibration.

Because `abcsmc` derives per-particle RNG seeds deterministically from the generation index and `n_particles`, **a resumed run produces the exact same particles, weights, distances, and seeds as an uninterrupted run**, provided the model, priors, distance, and `n_particles` are unchanged (and any custom variance adapter depends only on the population it is given).

```rust
use abcsmc::{
    JsonlObserver, RunLog, StdoutObserver, resume_quantiles_with,
};

let log_path = "output/runs/my-run/run.jsonl";
let log = RunLog::read(log_path)?;

// Reopen the same log in append mode (trims any partial trailing line)
let observer = (
    StdoutObserver::new(),
    JsonlObserver::append("output/runs", "my-run")?,
);

// Pass the run's full schedule; completed generations are skipped automatically.
// You can also append extra quantiles to extend a finished run.
let new_generations = resume_quantiles_with(
    &model,
    &distance,
    &[0.1, 0.05, 0.01, 0.005, 0.002],
    &log,
    "Extended calibration",
    &observer,
)?;
```

### Resume Functions by Schedule Type

| Driver               | Resume Function         | Behavior                                                                                                                              |
| -------------------- | ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `run_with`           | `resume_with`           | Verifies logged tolerances match `tolerances[..completed]`; runs the remaining entries.                                               |
| `run_quantiles_with` | `resume_quantiles_with` | Recomputes the quantile schedule from logged generation 0; runs remaining entries.                                                    |
| `run_adaptive_with`  | `resume_adaptive_with`  | Replays `Adaptive::next_tolerance` over logged generations to verify consistency, then continues until a stopping condition triggers. |
| `Sampler::start`     | `Sampler::resume`       | Takes a `Population` (`Population::from(&last_gen)`, or `logged_gen.population()` with `serde`) and `completed` count directly, without requiring `serde`. |

### Safety Checks on Resume

- **Partial lines and in-progress generations**: `RunLog::read` ignores an incomplete final line from a crash, and `JsonlObserver::append` truncates it before appending `run_resumed`. A generation that was partway through when the process stopped starts over cleanly.
- **Model mismatch protection**: `resume_*_with` verifies that parameter count, parameter names, `Real`/`Int` kinds, prior definitions, and completed generation tolerances match the log, returning an `io::ErrorKind::InvalidInput` error if anything drifted.
- **Return value**: `resume_*_with` returns only the newly run generations (empty if the schedule was already complete). Combine them with `log.generations` if you need the full history.
