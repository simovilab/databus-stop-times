// ─── Phase 2: access control and Models ──────────────────────────────────────
// HAND-WRITTEN mirror of the "Phase 2" block of
// packages/studio/src/stoptimes/studio/schemas.py. The generated api.gen.ts does
// not have these routes yet; once `pnpm gen:api` runs against a server that
// serves them, replace each alias below with `Schemas['<Name>']` and delete this file.

export type Role = 'viewer' | 'operator'
export type AuthMode = 'local' | 'token'

/** `GET /api/me`. In token mode a missing or unknown token is a 401, not a `Me`. */
export interface Me {
  name: string
  role: Role
  auth: AuthMode
}

/** WebSocket subprotocol marker; the token is offered as the second subprotocol. */
export const WS_BEARER_SUBPROTOCOL = 'studio.bearer'
/** Close code the server uses when the WebSocket token is not accepted. */
export const WS_UNAUTHORIZED_CLOSE = 4401
/** Tokens are URL-safe so they are valid in a subprotocol header. */
export const TOKEN_PATTERN = /^[A-Za-z0-9_-]{24,128}$/

export interface HorizonScoreOut {
  horizon_min_s: number
  horizon_max_s: number | null
  n: number
  mae_s: number
  rmse_s: number | null
  median_ae_s: number | null
}

export interface PinRef {
  source: string
  pin: string
}

export interface ModelSummary {
  artifact_id: string
  family: string
  /** ScopeLevel value */
  scope: string
  source_id: string | null
  routes: string[]
  /** metrics["test_mae_seconds"] */
  metric: number | null
  /** ISO datetime */
  created: string
  pinned_as: PinRef[]
}

export interface RegistryInfo {
  uri: string
  kind: 'directory' | 'mlflow'
  can_promote: boolean
  reason: string | null
}

export interface ModelList {
  registry: RegistryInfo
  models: ModelSummary[]
  /** "<name>: <why>" for unreadable artifacts */
  skipped: string[]
}

export interface ModelDetail {
  summary: ModelSummary
  target: string
  format: string
  features: string[]
  params: Record<string, unknown>
  /** DataWindow: dataset, dataset_sha256, sources, start, end, n_samples, n_train, n_test */
  data: Record<string, unknown>
  /** Provenance: created_at, git_sha, python_version, lib_versions, seed, ... */
  provenance: Record<string, unknown>
  metrics: Record<string, number | null>
  scores_by_horizon: HorizonScoreOut[]
  tags: string[]
  registry: RegistryInfo
  /** raw markdown of card.md, null when there is none */
  card: string | null
  location: string
}

export interface Pin {
  source: string
  /** "global", "route:<id>", "route:<id>/<direction>", "trip:<id>" */
  pin: string
  artifact_id: string | null
  promotions: number
  can_rollback: boolean
  /** What a rollback would restore; null when there is no earlier promotion. */
  previous_artifact_id: string | null
  artifact_exists: boolean
}

export interface PinList {
  sources: string[]
  pins: Pin[]
}

export interface PromoteRequest {
  source: string
  pin: string
  /** must equal the artifact id */
  confirm: string
}

export interface PromoteResult {
  artifact_id: string
  pin: string
  source: string
  profile_path: string
  history_path: string
  promotions_for_pin: number
}

export interface RollbackRequest {
  source: string
  pin: string
  /** must equal the pin key */
  confirm: string
}

export interface RollbackResult {
  pin: string
  source: string
  restored_artifact_id: string
  profile_path: string
  history_path: string
  warning: string | null
}

export interface ModelQuery {
  source?: string
  route?: string
  family?: string
  refresh?: boolean
}

/** Same patterns as PromoteRequest / RollbackRequest. */
export const SOURCE_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]*$/
export const PIN_PATTERN = /^(global|route:[^/\s]+(\/[01])?|trip:\S+)$/
