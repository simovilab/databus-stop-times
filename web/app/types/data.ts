// ─── Phase 4: Data ───────────────────────────────────────────────────────────
// Response types come from the generated schema (api.gen.ts). The job `config`
// bodies are untyped in OpenAPI (POST /api/jobs takes a dict), so those are
// hand-written mirrors of the "Phase 4: Data" block of
// packages/studio/src/stoptimes/studio/schemas.py.
import type { components } from './api.gen'

type S = components['schemas']

export type DatasetSummary = S['DatasetSummary']
export type DatasetList = S['DatasetList']
export type DatasetDetail = S['DatasetDetail']
export type DatasetRegister = S['DatasetRegister']
export type DatasetFetch = S['DatasetFetch']
export type SourceDoc = S['SourceDoc']
export type FeedCheck = S['FeedCheck']
export type FeedCheckRequest = S['FeedCheckRequest']
export type SourcesCapability = S['SourcesCapability']
export type DatasetDiagnosis = S['DatasetDiagnosis']
export type DiagnosisReport = S['DiagnosisReport']
export type Finding = S['Finding']
export type FindingGroup = S['FindingGroup']
export type Coverage = S['Coverage']
export type DayCount = S['DayCount']
export type DataOptions = S['DataOptions']
export type RecorderList = S['RecorderList']
export type RecorderSummary = S['RecorderSummary']
export type RecorderStatus = S['RecorderStatus']
export type RecorderFeedStats = S['RecorderFeedStats']
export type SpoolStats = S['SpoolStats']
export type DatasetFormat = NonNullable<DatasetSummary['format']>
export type DatasetKindName = DatasetSummary['kind']
export type SeverityName = Finding['severity']

/** The Data pages that sit beside `/data/<name>`; a dataset cannot take these names in the UI. */
export const RESERVED_DATASET_NAMES: readonly string[] = ['build', 'recorder', 'agencies']
export const DATASET_NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$/
export const DAY_RANGE_PATTERN = /^\d{4}-\d{2}-\d{2}:\d{4}-\d{2}-\d{2}$/

/** `Job.result` of a succeeded `data.arrivals` or `data.frame` job. */
export interface BuildResult {
  source: string
  observations?: number | null
  arrivals?: number | null
  rows?: number | null
  labeled_rows?: number | null
  by_method?: Record<string, number>
  train_rows?: number | null
  val_rows?: number | null
  train_days?: number | null
  val_days?: number | null
  skipped?: unknown
  assets?: string | null
  asset_sha256?: Record<string, string>
  out: string
  registered?: string | null
}

/** `Job.result` of a succeeded `data.diagnose` job. */
export interface DiagnoseResult {
  dataset: string
  verdict: string
  verdict_severity: SeverityName
  counts: Record<string, number>
}

export const COMPACT_FEEDS = ['mbta_vp', 'bucr_navsat'] as const
