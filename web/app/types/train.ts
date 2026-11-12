// ─── Phase 3: Train ──────────────────────────────────────────────────────────
// HAND-WRITTEN mirror of the "Phase 3: Train" block of
// packages/studio/src/stoptimes/studio/schemas.py (see types/models.ts for why).
import type { RegistryInfo } from './models'

/** Names must match this (it becomes the artifact id and the file name). */
export const EXPERIMENT_NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._=-]{0,127}$/
/** Experiment names that would collide with the /train/new and /train/runs pages. */
export const RESERVED_EXPERIMENT_NAMES: readonly string[] = ['new', 'runs']

export interface ExperimentSummary {
  name: string
  family: string | null
  target: string | null
  sources: string[]
  datasets: string[]
  n_features: number
  split_kind: string | null
  /** ISO datetime */
  modified_at: string
  valid: boolean
  problem: string | null
}

export interface ExperimentList {
  experiments: ExperimentSummary[]
}

export type ParamScalar = string | number | boolean | null
export interface ParamRange { kind: 'range'; low: number; high: number; step?: number | null; log?: boolean }
export interface ParamChoices { kind: 'choices'; choices: ParamScalar[] }
export type ParamValue = ParamScalar | ParamRange | ParamChoices

export type SplitKind = 'time' | 'trip' | 'kfold'

/** The core Experiment contract as JSON. Unknown keys are kept on save. */
export interface ExperimentJson {
  name: string
  data: {
    sources: string[]
    datasets: string[]
    start_date?: string | null
    end_date?: string | null
    routes?: string[]
    [k: string]: unknown
  }
  target: string
  model: { family: string; params: Record<string, ParamValue>; [k: string]: unknown }
  features: string[]
  split: { kind: SplitKind; train_fraction?: number; test_fraction?: number; n_folds?: number; [k: string]: unknown }
  seed: number
  outputs: { registry_dir?: string; tags: string[]; [k: string]: unknown }
  baselines: string[]
  [k: string]: unknown
}

export interface ExperimentDoc {
  name: string
  experiment: ExperimentJson
  yaml: string
  /** ISO datetime */
  modified_at: string
}

export interface DatasetCheck {
  name: string
  found: boolean
  where: string | null
}

export interface ExperimentPlan {
  plan: Record<string, unknown>
  artifact_id: string
  artifact_exists: boolean
  registry: RegistryInfo
  can_run: boolean
  reason: string | null
  datasets: DatasetCheck[]
}

export interface ParamOption {
  name: string
  default: unknown
  type_hint: string
  description: string
  tunable: boolean
}

export interface FamilyOption {
  name: string
  description: string
  params: ParamOption[]
}

export interface NamedOption {
  name: string
  description: string
  tags: string[]
}

export interface TrainOptions {
  available: boolean
  reason: string | null
  targets: NamedOption[]
  families: FamilyOption[]
  baselines: NamedOption[]
  default_baselines: string[]
  features: NamedOption[]
  split_kinds: string[]
  registry: RegistryInfo
  can_run: boolean
  tracking: boolean
}

/** One registered frame the builder can train on. `features` lists what a live frame holds; null means no restriction known. */
export interface TrainDataset {
  name: string
  kind: string
  live: boolean
  features: string[] | null
  date_start: string | null
  date_end: string | null
  row_count: number | null
}

export interface TrainDatasets {
  datasets: TrainDataset[]
}

export interface TrainRunConfig {
  experiment: string
  overwrite: boolean
  track: boolean
}

/** `Job.result` of a succeeded `train.run` job. */
export interface TrainResult {
  artifact_id: string
  family: string
  metrics: Record<string, number | null>
}
