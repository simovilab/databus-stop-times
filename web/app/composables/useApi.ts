import type { FetchError } from 'ofetch'
import type {
  Source,
  RunInfo,
  RunMetrics,
  ResultRow,
  CreateRunRequest,
  CreateRunResponse,
  ApiErrorShape,
  Capabilities,
  Job,
  JobCreate,
  JobKind,
  JobList,
  JobState,
  LogChunk,
  Me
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

  constructor(shape: ApiErrorShape) {
    super(shape.message)
    this.name = 'ApiError'
    this.status = shape.status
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
    typeof detail === 'string'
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

/**
 * Typed wrappers for the Studio API (serves the old val routes at the same paths).
 * Base URL: NUXT_PUBLIC_API_BASE. Failures throw ApiError.
 */
export function useApi() {
  const baseURL = useRuntimeConfig().public.apiBase as string
  const fetcher = getFetcher(baseURL)

  async function request<T>(path: string, opts: Parameters<Fetcher>[1] = {}): Promise<T> {
    try {
      return (await fetcher<T>(path, opts as never)) as T
    } catch (err) {
      throw toApiError(err)
    }
  }

  return {
    baseURL,
    request,
    getHealth: () => request<unknown>('/api/health'),
    getSources: () => request<Source[]>('/api/sources'),
    getPredictors: () => request<string[]>('/api/predictors'),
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
    getJobLog: (id: string, offset = 0, limit?: number) =>
      request<LogChunk>(`/api/jobs/${encodeURIComponent(id)}/log`, { query: { offset, limit } })
  }
}
