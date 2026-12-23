import type { FetchError } from 'ofetch'
import type {
  Source,
  RunInfo,
  RunMetrics,
  ResultRow,
  CreateRunRequest,
  CustomModel,
  CreateRunResponse,
  ApiErrorShape,
  Capabilities,
  CurveResponse,
  Job,
  JobCreate,
  JobKind,
  JobList,
  JobState,
  LogChunk,
  Me,
  ModelDetail,
  ModelList,
  ModelQuery,
  PinList,
  PromoteRequest,
  PromoteResult,
  RollbackRequest,
  RollbackResult,
  ExperimentDoc,
  ExperimentJson,
  ExperimentList,
  ExperimentPlan,
  TrainDatasets,
  TrainOptions,
  DatasetList,
  DatasetDetail,
  DatasetDiagnosis,
  DatasetSummary,
  DatasetRegister,
  DatasetFetch,
  SourceDoc,
  FeedCheck,
  FeedCheckRequest,
  DataOptions,
  RecorderList,
  RecorderStatus
} from '~/types/api'

export interface JobQuery {
  state?: JobState
  kind?: JobKind
  limit?: number
}

/** Every failure from the API layer is one of these (network errors have status null). */
export class ApiError extends Error implements ApiErrorShape {
  readonly status: number | null
  readonly detail: unknown
  readonly url: string
  /** Read by Nuxt's createError, so useAsyncData's `error.statusCode` is the HTTP status. */
  readonly statusCode: number | undefined

  constructor(shape: ApiErrorShape) {
    super(shape.message)
    this.name = 'ApiError'
    this.status = shape.status
    this.statusCode = shape.status ?? undefined
    this.detail = shape.detail
    this.url = shape.url
  }
}

function toApiError(err: unknown): ApiError {
  if (err instanceof ApiError) return err
  const e = err as FetchError
  const status = e?.response?.status ?? null
  const data = e?.data as { detail?: unknown } | undefined
  const detail = data?.detail ?? data ?? null
  const message =
    status === 403
      ? 'Your access is read-only, so the server refused this action.'
      : typeof detail === 'string'
      ? detail
      : status !== null
        ? `${e.response?.statusText || 'request failed'} (${status})`
        : 'API unreachable'
  return new ApiError({ status, message, detail, url: String(e?.request ?? '') })
}

type Fetcher = ReturnType<typeof $fetch.create>
let cached: { base: string; fetcher: Fetcher } | null = null

/** One $fetch instance for the whole app, bound to runtimeConfig.public.apiBase. */
function getFetcher(baseURL: string): Fetcher {
  if (!cached || cached.base !== baseURL) {
    cached = { base: baseURL, fetcher: $fetch.create({ baseURL }) }
  }
  return cached.fetcher
}

function uploadZip(
  baseURL: string,
  token: string | null,
  name: string,
  file: File,
  q: { source: string; overwrite: boolean },
  onProgress?: (fraction: number) => void
): Promise<DatasetSummary> {
  const query = new URLSearchParams({ source: q.source, overwrite: String(q.overwrite) })
  const url = `${baseURL.replace(/\/$/, '')}/api/datasets/${encodeURIComponent(name)}/file?${query}`
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('PUT', url)
    xhr.setRequestHeader('Content-Type', 'application/zip')
    if (token) xhr.setRequestHeader('Authorization', `Bearer ${token}`)
    xhr.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total) }
    xhr.onerror = () => reject(new ApiError({ status: null, message: 'API unreachable', detail: null, url }))
    xhr.onload = () => {
      let body: unknown = null
      try { body = JSON.parse(xhr.responseText) } catch { /* not JSON */ }
      if (xhr.status >= 200 && xhr.status < 300) return resolve(body as DatasetSummary)
      const detail = (body as { detail?: unknown } | null)?.detail ?? body
      const message =
        xhr.status === 403 ? 'Your access is read-only, so the server refused this action.'
        : xhr.status === 413 ? (typeof detail === 'string' ? detail : 'The upload is larger than the server allows.')
        : typeof detail === 'string' ? detail
        : `${xhr.statusText || 'request failed'} (${xhr.status})`
      reject(new ApiError({ status: xhr.status, message, detail, url }))
    }
    xhr.send(file)
  })
}

/**
 * Typed wrappers for the Studio API (serves the old val routes at the same paths).
 * Base URL: NUXT_PUBLIC_API_BASE. Failures throw ApiError.
 */
export function useApi() {
  const baseURL = useRuntimeConfig().public.apiBase as string
  const fetcher = getFetcher(baseURL)
  const { token, locked } = sessionState()

  async function request<T>(path: string, opts: Parameters<Fetcher>[1] = {}): Promise<T> {
    // Token mode: every call carries the bearer token. Never in the URL.
    const auth = token.value ? { Authorization: `Bearer ${token.value}` } : {}
    const headers = { ...((opts?.headers as Record<string, string> | undefined) ?? {}), ...auth }
    try {
      return (await fetcher<T>(path, { ...opts, headers } as never)) as T
    } catch (err) {
      const e = toApiError(err)
      // Missing or unknown token: the shell swaps the page for the sign-in screen.
      if (e.status === 401) locked.value = true
      throw e
    }
  }

  return {
    baseURL,
    request,
    getHealth: () => request<unknown>('/api/health'),
    getSources: () => request<Source[]>('/api/sources'),
    getPredictors: () => request<string[]>('/api/predictors'),
    getCustomModels: () => request<CustomModel[]>('/api/custom-models'),
    createRun: (req: CreateRunRequest) =>
      request<CreateRunResponse>('/api/runs', { method: 'POST', body: req }),
    getRuns: () => request<RunInfo[]>('/api/runs'),
    getRun: (id: string) => request<RunInfo>(`/api/runs/${id}`),
    getMetrics: (id: string, withStats = false) =>
      request<RunMetrics>(`/api/runs/${id}/metrics`, {
        query: withStats ? { stats: 1 } : undefined
      }),
    getResults: (id: string, opts?: { predictor?: string; limit?: number }) =>
      request<ResultRow[]>(`/api/runs/${id}/results`, { query: opts }),
    deleteRun: async (id: string): Promise<void> => {
      await request(`/api/runs/${id}`, { method: 'DELETE' })
    },
    getTelemetry: <T>() => request<T>('/api/telemetry'),
    getTelemetryEvents: <T>(limit = 100) => request<T>('/api/telemetry/events', { query: { limit } }),

    // ── Studio ──
    getCapabilities: () => request<Capabilities>('/api/capabilities'),
    getMe: () => request<Me>('/api/me'),
    listJobs: (q: JobQuery = {}) =>
      request<JobList>('/api/jobs', { query: q }).then((r) => r.jobs),
    getJob: (id: string) => request<Job>(`/api/jobs/${encodeURIComponent(id)}`),
    createJob: (body: JobCreate) => request<Job>('/api/jobs', { method: 'POST', body }),
    cancelJob: (id: string) =>
      request<Job>(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' }),
    getJobCurve: (id: string) => request<CurveResponse>(`/api/jobs/${encodeURIComponent(id)}/curve`),
    getModelCurve: (artifactId: string) =>
      request<CurveResponse>(`/api/models/${encodeURIComponent(artifactId)}/curve`),
    getJobLog: (id: string, offset = 0, limit?: number) =>
      request<LogChunk>(`/api/jobs/${encodeURIComponent(id)}/log`, { query: { offset, limit } }),

    // ── Models (phase 2) ──
    listModels: (q: ModelQuery = {}) =>
      request<ModelList>('/api/models', { query: { ...q, refresh: q.refresh ? 'true' : undefined } }),
    getModel: (artifactId: string) => request<ModelDetail>(`/api/models/${encodeURIComponent(artifactId)}`),
    listPins: (source?: string) => request<PinList>('/api/pins', { query: { source: source || undefined } }),
    promoteModel: (artifactId: string, body: PromoteRequest) =>
      request<PromoteResult>(`/api/models/${encodeURIComponent(artifactId)}/promote`, { method: 'POST', body }),
    rollbackPin: (body: RollbackRequest) =>
      request<RollbackResult>('/api/pins/rollback', { method: 'POST', body }),

    // ── Train (phase 3) ──
    listExperiments: () => request<ExperimentList>('/api/experiments'),
    getExperiment: (name: string) => request<ExperimentDoc>(`/api/experiments/${encodeURIComponent(name)}`),
    saveExperiment: (name: string, experiment: ExperimentJson) =>
      request<ExperimentDoc>(`/api/experiments/${encodeURIComponent(name)}`, { method: 'PUT', body: { experiment } }),
    deleteExperiment: async (name: string): Promise<void> => {
      await request(`/api/experiments/${encodeURIComponent(name)}`, { method: 'DELETE' })
    },
    getExperimentPlan: (name: string) => request<ExperimentPlan>(`/api/experiments/${encodeURIComponent(name)}/plan`),
    getTrainOptions: () => request<TrainOptions>('/api/train/options'),
    getTrainDatasets: () => request<TrainDatasets>('/api/train/datasets'),

    // ── Data (phase 4) ──
    listDatasets: () => request<DatasetList>('/api/datasets'),
    getDataset: (name: string, q: { static?: string; gap_threshold_s?: number } = {}) =>
      request<DatasetDetail>(`/api/datasets/${encodeURIComponent(name)}`, {
        query: { static: q.static || undefined, gap_threshold_s: q.gap_threshold_s }
      }),
    getDiagnosis: (name: string) => request<DatasetDiagnosis>(`/api/datasets/${encodeURIComponent(name)}/diagnosis`),
    registerDataset: (body: DatasetRegister) => request<DatasetSummary>('/api/datasets', { method: 'POST', body }),
    removeDataset: async (name: string): Promise<void> => {
      await request(`/api/datasets/${encodeURIComponent(name)}`, { method: 'DELETE' })
    },
    getDataOptions: () => request<DataOptions>('/api/data/options'),
    listRecorders: () => request<RecorderList>('/api/recorders'),
    // ── Agencies and static GTFS intake ──
    getSource: (name: string) => request<SourceDoc>(`/api/sources/${encodeURIComponent(name)}`),
    createSource: (config: Record<string, unknown>) => request<SourceDoc>('/api/sources', { method: 'POST', body: config }),
    saveSource: (name: string, config: Record<string, unknown>) =>
      request<SourceDoc>(`/api/sources/${encodeURIComponent(name)}`, { method: 'PUT', body: config }),
    deleteSource: async (name: string): Promise<void> => {
      await request(`/api/sources/${encodeURIComponent(name)}`, { method: 'DELETE' })
    },
    checkFeed: (body: FeedCheckRequest) => request<FeedCheck>('/api/sources/check', { method: 'POST', body }),
    fetchDataset: (body: DatasetFetch) => request<DatasetSummary>('/api/datasets/fetch', { method: 'POST', body }),
    /** The zip goes up as the raw body; XMLHttpRequest is used because fetch cannot report upload progress. */
    uploadDataset: (
      name: string,
      file: File,
      q: { source: string; overwrite: boolean },
      onProgress?: (fraction: number) => void
    ) => uploadZip(baseURL, token.value, name, file, q, onProgress),
    getRecorder: (name: string) => request<RecorderStatus>(`/api/recorders/${encodeURIComponent(name)}`)
  }
}
