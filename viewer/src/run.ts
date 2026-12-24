// The run.jsonl event model and a reducer that folds events into a RunState.
// Every source (dropped file, tailed file handle, server stream) produces
// lines; this module is the only place that knows what they mean.

export type ParamKind = "real" | "int";

// A prior as logged: its family under `type`, then its parameters by name.
export type PriorSpec = { type: string } & Record<string, number | string>;

export interface ParamMeta {
  name: string;
  kind: ParamKind;
  // Absent in logs written before priors were logged.
  prior?: PriorSpec;
}

// `Family(name = value, ...)`, such as `Uniform(a = 0.5, b = 3)`.
export function priorLabel(prior: PriorSpec): string {
  const fields = Object.entries(prior)
    .filter(([name]) => name !== "type")
    .map(([name, value]) => `${name} = ${value}`);
  return `${prior.type}(${fields.join(", ")})`;
}

export interface GenerationStats {
  tolerance: number | null;
  accepted: number;
  attempts: number;
  acceptance_ratio: number;
  ess: number;
  perplexity: number;
  duration_seconds: number;
}

export interface Particle {
  params: number[];
  weight: number;
  distance: number;
  seed: string;
}

// One series of a simulation or of the observed data, on the shared index
// axis. A simulation has one per quantity the model exposes (cases and
// hospitalizations, say); each is drawn against the observed series of the
// same name. `name` is null for the single series of a model that names none.
// Non-finite values are written as null.
export interface Series {
  name: string | null;
  values: (number | null)[];
}

export interface Trajectory {
  particle: number;
  series: Series[];
}

// A simulation the generation rejected: its distance exceeded the tolerance.
export interface RejectedTrajectory {
  distance: number;
  series: Series[];
}

export interface Generation {
  generation: number;
  tolerance: number | null;
  status: "running" | "completed" | "abandoned";
  stats: GenerationStats | null;
  particles: Particle[];
  trajectories: Trajectory[];
  // A sample of the generation's rejected simulations.
  rejected: RejectedTrajectory[];
  // Accepted so far while running: params and distance only, no weights yet.
  live: { params: number[]; distance: number }[];
  liveAccepted: number;
  liveAttempts: number;
}

export interface ProjectedTrajectory {
  weight: number;
  series: Series[];
}

// Posterior particles simulated under a scenario, appended to the log after
// the run. A later projection with the same label replaces the earlier one.
export interface Projection {
  label: string;
  trajectories: ProjectedTrajectory[];
}

// Data to set the projections against that the run was not fitted to, such
// as a held-out stretch of the observed series, appended after the run. Each
// series is drawn on the projections of its name. A later comparison with
// the same label replaces the earlier one.
export interface Comparison {
  label: string;
  series: Series[];
}

// A position on the series' axis that the charts mark with a vertical line:
// a day the distance scores on, when a change takes effect. Logged with the
// run, and added to by `markers` events appended after it.
export interface Marker {
  x: number;
  label: string | null;
}

// A range one series is fitted to at an x position, drawn as a whisker on
// that series' charts: the floor and ceiling the distance scores against,
// and a point estimate when there is one. Logged with the run, and added to
// by `ranges` events appended after it.
export interface TargetRange {
  x: number;
  lower: number;
  upper: number;
  value: number | null;
  // The series the range is on; null for the unnamed one.
  series: string | null;
}

// The dates the series' indices stand for: index i is `start + i *
// step_days` days. Logged with the run, or set by a `calendar` event
// appended after it (the latest wins).
export interface LoggedCalendar {
  start: string;
  step_days: number;
}

export interface RunState {
  id: string | null;
  description: string | null;
  distanceDescription: string | null;
  version: number | null;
  nParticles: number;
  nGenerations: number;
  quantiles: number[] | null;
  params: ParamMeta[];
  // The observed series the distance fits; empty when it gives none.
  observed: Series[];
  markers: Marker[];
  ranges: TargetRange[];
  calendar: LoggedCalendar | null;
  generations: Generation[];
  projections: Projection[];
  comparisons: Comparison[];
  status: "empty" | "running" | "finished";
  lines: number;
  badLines: number;
}

export type RunEvent =
  | {
      type: "run_started";
      version: number;
      id: string;
      // Absent in logs written before descriptions existed.
      description?: string | null;
      distance_description?: string | null;
      n_particles: number;
      n_generations: number;
      quantiles: number[] | null;
      params: ParamMeta[];
      // Logs written before series had names hold one series' values here,
      // or null for none.
      observed: Series[] | (number | null)[] | null;
      // Absent in logs written before markers existed.
      markers?: Marker[];
      // Absent in logs written before ranges existed.
      ranges?: TargetRange[];
      // Absent in logs written before calendars existed.
      calendar?: LoggedCalendar | null;
    }
  | { type: "generation_started"; generation: number; tolerance: number | null }
  | {
      type: "progress";
      generation: number;
      accepted: number;
      attempts: number;
      batch: { params: number[]; distance: number }[];
      trajectories?: LoggedTrajectory<{ particle: number }>[];
      rejected?: LoggedTrajectory<{ distance: number }>[];
    }
  | {
      type: "generation_completed";
      generation: number;
      stats: GenerationStats;
      particles: Particle[];
      trajectories: LoggedTrajectory<{ particle: number }>[];
      // Absent in logs written before rejected simulations were logged.
      rejected?: LoggedTrajectory<{ distance: number }>[];
    }
  | { type: "generation_abandoned"; generation: number }
  | { type: "run_finished"; generations: number }
  | { type: "run_resumed"; completed: number; n_generations: number }
  | {
      type: "projection";
      label: string;
      trajectories: LoggedTrajectory<{ weight: number }>[];
    }
  | { type: "comparison"; label: string; series: Series[] }
  | { type: "markers"; markers: Marker[] }
  | { type: "ranges"; ranges: TargetRange[] }
  | { type: "calendar"; calendar: LoggedCalendar };

// A logged trajectory: its `series`, or in logs written before series had
// names the `values` of one unnamed series.
type LoggedTrajectory<T> = T &
  ({ series: Series[] } | { values: (number | null)[] });

function seriesOf<T>(logged: LoggedTrajectory<T>): T & { series: Series[] } {
  if ("series" in logged) return logged;
  const { values, ...rest } = logged;
  return { ...rest, series: [{ name: null, values }] } as T & {
    series: Series[];
  };
}

// The observed series of a `run_started` event, in either form.
function observedOf(observed: Series[] | (number | null)[] | null): Series[] {
  if (!observed || observed.length === 0) return [];
  const first = observed[0];
  if (first === null || typeof first === "number")
    return [{ name: null, values: observed as (number | null)[] }];
  return observed as Series[];
}

// Looks up the series called `name` (null for the unnamed one).
export function seriesNamed(
  series: Series[],
  name: string | null,
): (number | null)[] | null {
  return series.find((s) => s.name === name)?.values ?? null;
}

// Every series name the run has, observed ones first, then those only the
// trajectories or projections carry, each once in order of appearance.
export function seriesNames(run: RunState): (string | null)[] {
  const names: (string | null)[] = [];
  const add = (series: Series[]) => {
    for (const s of series) if (!names.includes(s.name)) names.push(s.name);
  };
  add(run.observed);
  for (const g of run.generations) {
    for (const t of g.trajectories) add(t.series);
    for (const t of g.rejected) add(t.series);
  }
  for (const p of run.projections)
    for (const t of p.trajectories) add(t.series);
  return names;
}

export function emptyRun(): RunState {
  return {
    id: null,
    description: null,
    distanceDescription: null,
    version: null,
    nParticles: 0,
    nGenerations: 0,
    quantiles: null,
    params: [],
    observed: [],
    generations: [],
    markers: [],
    ranges: [],
    calendar: null,
    projections: [],
    comparisons: [],
    status: "empty",
    lines: 0,
    badLines: 0,
  };
}

function generationAt(state: RunState, index: number): Generation {
  while (state.generations.length <= index) {
    state.generations.push({
      generation: state.generations.length,
      tolerance: null,
      status: "running",
      stats: null,
      particles: [],
      trajectories: [],
      rejected: [],
      live: [],
      liveAccepted: 0,
      liveAttempts: 0,
    });
  }
  return state.generations[index]!;
}

// Mutates `state` in place and returns it, so a Vue `reactive` state updates
// without re-cloning particle arrays on every event.
export function applyEvent(state: RunState, event: RunEvent): RunState {
  switch (event.type) {
    case "run_started": {
      Object.assign(state, emptyRun(), {
        lines: state.lines,
        badLines: state.badLines,
        id: event.id,
        description: event.description ?? null,
        distanceDescription: event.distance_description ?? null,
        version: event.version,
        nParticles: event.n_particles,
        nGenerations: event.n_generations,
        quantiles: event.quantiles,
        params: event.params,
        observed: observedOf(event.observed),
        markers: event.markers ?? [],
        ranges: event.ranges ?? [],
        calendar: event.calendar ?? null,
        status: "running",
      });
      break;
    }
    case "generation_started": {
      const g = generationAt(state, event.generation);
      g.tolerance = event.tolerance;
      g.status = "running";
      // A resumed run starts the generation it was stopped in over.
      g.trajectories = [];
      g.rejected = [];
      g.live = [];
      g.liveAccepted = 0;
      g.liveAttempts = 0;
      break;
    }
    case "progress": {
      const g = generationAt(state, event.generation);
      g.liveAccepted = event.accepted;
      g.liveAttempts = event.attempts;
      for (const accepted of event.batch) g.live.push(accepted);
      for (const t of event.trajectories ?? [])
        g.trajectories.push(seriesOf(t));
      for (const r of event.rejected ?? []) g.rejected.push(seriesOf(r));
      break;
    }
    case "generation_completed": {
      const g = generationAt(state, event.generation);
      g.status = "completed";
      g.tolerance = event.stats.tolerance;
      g.stats = event.stats;
      g.particles = event.particles;
      g.trajectories = event.trajectories.map(seriesOf);
      g.rejected = (event.rejected ?? []).map(seriesOf);
      g.live = [];
      g.liveAccepted = event.stats.accepted;
      g.liveAttempts = event.stats.attempts;
      break;
    }
    case "generation_abandoned": {
      generationAt(state, event.generation).status = "abandoned";
      state.status = "finished";
      break;
    }
    case "run_finished": {
      state.status = "finished";
      break;
    }
    case "run_resumed": {
      state.status = "running";
      state.nGenerations = event.n_generations;
      break;
    }
    // A labelled marker replaces an earlier one of the same label.
    case "markers": {
      for (const marker of event.markers) {
        const existing =
          marker.label === null
            ? -1
            : state.markers.findIndex((m) => m.label === marker.label);
        if (existing >= 0) state.markers[existing] = marker;
        else state.markers.push(marker);
      }
      break;
    }
    // A range replaces an earlier one on the same series at the same x.
    case "calendar": {
      state.calendar = event.calendar;
      break;
    }
    case "ranges": {
      for (const range of event.ranges) {
        const existing = state.ranges.findIndex(
          (r) => r.series === range.series && r.x === range.x,
        );
        if (existing >= 0) state.ranges[existing] = range;
        else state.ranges.push(range);
      }
      break;
    }
    case "projection": {
      const projection = {
        label: event.label,
        trajectories: event.trajectories.map(seriesOf),
      };
      const existing = state.projections.findIndex(
        (p) => p.label === event.label,
      );
      if (existing >= 0) state.projections[existing] = projection;
      else state.projections.push(projection);
      break;
    }
    case "comparison": {
      const comparison = { label: event.label, series: event.series };
      const existing = state.comparisons.findIndex(
        (c) => c.label === event.label,
      );
      if (existing >= 0) state.comparisons[existing] = comparison;
      else state.comparisons.push(comparison);
      break;
    }
  }
  return state;
}

// Parses one line and applies it. Blank lines are skipped; unparseable ones
// (a line still being written when a tail read it) are counted, not applied.
export function applyLine(state: RunState, line: string): RunState {
  const trimmed = line.trim();
  if (!trimmed) return state;
  state.lines += 1;
  let event: RunEvent;
  try {
    event = JSON.parse(trimmed) as RunEvent;
  } catch {
    state.badLines += 1;
    return state;
  }
  return applyEvent(state, event);
}

// Splits a byte stream into complete lines; a trailing partial line waits for
// the next chunk.
export class LineSplitter {
  private decoder = new TextDecoder();
  private carry = "";

  push(chunk: Uint8Array | string): string[] {
    const text =
      typeof chunk === "string"
        ? chunk
        : this.decoder.decode(chunk, { stream: true });
    const parts = (this.carry + text).split("\n");
    this.carry = parts.pop() ?? "";
    return parts;
  }

  // Returns the trailing partial line, if any, and resets.
  flush(): string[] {
    const rest = this.carry + this.decoder.decode();
    this.carry = "";
    return rest ? [rest] : [];
  }
}

export function currentGeneration(state: RunState): Generation | null {
  for (let i = state.generations.length - 1; i >= 0; i--) {
    const g = state.generations[i]!;
    if (g.status === "running") return g;
  }
  return null;
}

export function completedGenerations(state: RunState): Generation[] {
  return state.generations.filter((g) => g.status === "completed");
}
