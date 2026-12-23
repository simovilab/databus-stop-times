import type { components } from './api.gen'

// ─── Backend contract types ───────────────────────────────────────────────────
// Keep in sync with the stoptimes val FastAPI backend

export interface Source {
  name: string
  poll_interval_s: number
  vehicle_positions_url: string
  trip_updates_url: string
  gtfs_static_url: string
}

export interface RunParams {
  source: string
  predictors: string[]
  routes: string[]
  duration: string
}

export interface RunSummary {
  ticks: number
  samples_saved: number
  arrivals_saved: number
  results_saved: number
  /** Failed predictions, attempts and the first reason, by predictor id. */
  predictor_errors?: Record<string, number>
  predictor_attempts?: Record<string, number>
  predictor_first_error?: Record<string, string>
}

/** What a custom model's `model.yaml` says about it. */
export interface CustomModel {
  predictor_id: string
  name: string
  description: string | null
  author: string | null
  routes: string[]
  first_day: string | null
  last_day: string | null
  problem: string | null
}

export type RunStatus = 'pending' | 'running' | 'done' | 'error'

// ─── Provenance ────────────────────────────────────────────────────────────────
// Mirrors stoptimes.val.provenance.RunProvenance.to_dict() – optional/best-effort;
// every field may be null/absent when it could not be determined. Field names
// (etaval_git_sha, etaval_dirty, ...) are kept as-is: they're the JSON keys the
// backend actually serializes, not a display label -- see RunProvenance for why.

export interface RunProvenance {
  etaval_git_sha?: string | null
  etaval_dirty?: boolean | null
  gtfs_eta_git_sha?: string | null
  gtfs_eta_dirty?: boolean | null
  source_name?: string | null
  source_config_sha256?: string | null
  gtfs_snapshot?: string | null
  detectors?: Record<string, Record<string, unknown>>
  seed?: number | null
  predictor_ids?: string[]
  versions?: Record<string, string | null>
  created_at?: string | null
  /** SHA-256 of each custom model's folder, by predictor id. */
  custom_models?: Record<string, string>
}

export interface RunInfo {
  id: string
  params: RunParams
  status: RunStatus
  /** null for a run that failed before its first tick. */
  summary: RunSummary | null
  db_path: string
  started_at: number | string | null
  ended_at: number | string | null
  error: string | null
  provenance?: RunProvenance | null
}

export interface CreateRunRequest {
  source: string
  predictors: string[]
  routes: string[]
  duration: string
}

export interface CreateRunResponse {
  run_id: string
}

// ─── Metrics ──────────────────────────────────────────────────────────────────

// Bootstrap CI on MAE. Present only when metrics were fetched with ?stats=1.
export interface MaeCi {
  lo: number
  hi: number
  ci: number // e.g. 0.95
  n_boot: number // e.g. 1000
}

// Per-predictor inference-latency summary. null when unavailable (e.g. the
// predictor did not report timings for this run).
export interface LatencyStats {
  p50_s: number
  p95_s: number
  p99_s: number
  count: number
}

export interface PerPredictorMetric {
  predictor_id: string
  mae: number
  rmse: number
  mape: number
  bias: number
  count: number
  /** MAE over the prediction moments every predictor answered; null when there is none. */
  common_mae?: number | null
  common_count?: number
  /** Share (0–1) of all prediction moments that this predictor answered. */
  coverage?: number
  // Stats-layer additions (?stats=1 only) — optional/nullable, always.
  mae_ci?: MaeCi | null
  latency?: LatencyStats | null
}

export interface HorizonBucket {
  label: string
  predictor_id: string
  mae: number
  bias: number
  count: number
}

// Pairwise significance test between two predictors' errors.
export interface SignificanceResult {
  a: string
  b: string
  test: 'wilcoxon' | 'diebold_mariano'
  statistic: number
  p_value: number
  p_adjusted: number
  reject: boolean
  n: number
  diff_mean: number
}

// One horizon x tolerance calibration bin (nominal vs empirical coverage).
// Field names are the pinned contract; every field is treated as possibly
// absent since the exact backend serialization may vary.
export interface CalibrationBin {
  horizon_lo?: number
  horizon_hi?: number
  band_lo_s?: number
  band_hi_s?: number
  band_label?: string
  tolerance_s?: number
  n?: number
  nominal_coverage?: number
  empirical_coverage?: number
}

export interface RunMetrics {
  per_predictor: PerPredictorMetric[]
  horizon_buckets: HorizonBucket[]
  convergence: Record<string, unknown>[]
  head_to_head: Record<string, unknown>[]
  // Stats-layer additions (?stats=1 only) — optional, may be absent entirely
  // on a plain (non-stats) response.
  significance?: SignificanceResult[]
  calibration?: CalibrationBin[]
  seed?: number
}

// ─── Results ──────────────────────────────────────────────────────────────────

export interface ResultRow {
  trip_key: string
  predictor_id: string
  stop_id: string
  stop_sequence: number
  route_id: string
  error_s: number
  horizon_s: number
  dist_remaining_m: number
  stops_remaining: number
  predicted_arrival_epoch: number
  actual_arrival_epoch: number
  made_at_epoch: number
}

// ─── WebSocket stream frame types ─────────────────────────────────────────────

export interface Vehicle {
  trip_key: string
  route_id: string
  lat: number
  lon: number
  progress_m: number
}

export interface SnapshotFrame {
  type: 'snapshot'
  data: {
    run_id: string
    status: RunStatus
    summary: RunSummary
    started_at: number | string | null
  }
}

export interface TickFrame {
  type: 'tick'
  data: {
    tick: number
    header_timestamp: number
    samples_saved: number
    arrivals_saved: number
    results_saved: number
    new_results: ResultRow[]
    vehicles: Vehicle[]
  }
}

export interface EndFrame {
  type: 'end'
  data: {
    status: RunStatus
    summary: RunSummary
    error: string | null
  }
}

export type StreamFrame = SnapshotFrame | TickFrame | EndFrame

// ─── Studio jobs ──────────────────────────────────────────────────────────────
// Source of truth: the API's OpenAPI schema, generated into ./api.gen.ts by
// `API=<base> pnpm gen:api`. Never edit api.gen.ts by hand; re-run the generator.
// The validation types above stay hand-written because the API declares those
// bodies as untyped dicts. The WebSocket messages below are not in OpenAPI.

type Schemas = components['schemas']

export type JobKind = Schemas['JobKind']
export type JobState = Schemas['JobState']
export type JobCreate = Schemas['JobCreate']
export type JobProgress = Schemas['JobProgress']
export type Job = Schemas['Job']
export type JobList = Schemas['JobList']
export type LogChunk = Schemas['LogChunk']
export type Capabilities = Schemas['Capabilities']
export type KindCapability = Schemas['KindCapability']
export type FieldError = Schemas['ValidationError']

export const TERMINAL_JOB_STATES: readonly JobState[] = ['succeeded', 'failed', 'cancelled', 'lost']

/** Messages on WS /api/jobs/{id}/stream?offset=<bytes>. */
export interface JobLogMessage {
  type: 'log'
  offset: number
  text: string
}
export interface JobStateMessage {
  type: 'state'
  job: Job
}
export interface JobProgressMessage {
  type: 'progress'
  progress: JobProgress
}
/** New training-curve points; the first message after connecting replays every point so far. */
export interface JobCurveMessage {
  type: 'curve'
  /** Rows of `[round, train, val]`; rounds count from 1, `val` is null without validation days. */
  points: Array<[number, number | null, number | null]>
  metric: string
  unit: string
  n_estimators: number | null
  final: boolean
  best_round: number | null
  stopped_early: boolean
  n_rounds: number | null
}
export type JobStreamMessage = JobLogMessage | JobStateMessage | JobProgressMessage | JobCurveMessage

/** Loss per boosting round (`GET /api/jobs/{id}/curve`, `GET /api/models/{id}/curve`). */
export interface TrainingCurve {
  metric: string
  unit: string
  n_estimators: number | null
  rounds: number[]
  train: Array<number | null>
  val: Array<number | null> | null
  best_round: number | null
  stopped_early: boolean
  n_rounds: number
  /** False while the fit is still running. */
  complete: boolean
}
export interface CurveResponse {
  curve: TrainingCurve | null
}

/** Uniform error shape thrown by useApi. */
export interface ApiErrorShape {
  status: number | null
  message: string
  detail: unknown
  url: string
}

// Phase 2 (access control, Models): hand-written until the generator catches up.
export * from './models'
export * from './train'
export * from './data'
