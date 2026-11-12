import type { NuxtApp } from '#app'
import type { Capabilities, DataOptions, DatasetList, RecorderList, Source, SourceDoc } from '~/types/api'

// Same rule as useTrain: navigation paints from what is loaded; only a refresh asks again.
function cached<T>(key: string, nuxtApp: NuxtApp, ctx: { cause: string }): T | undefined {
  if (ctx.cause === 'refresh:manual' || ctx.cause === 'refresh:hook') return undefined
  return (nuxtApp.payload.data[key] as T | undefined) ?? undefined
}

/** `GET /api/datasets`, shared under the key `datasets`. */
export function useDatasetList() {
  const api = useApi()
  return useAsyncData<DatasetList | null>('datasets', () => api.listDatasets(), { default: () => null, getCachedData: cached })
}

/** `GET /api/data/options`, shared under the key `data-options`. */
export function useDataOptions() {
  const api = useApi()
  return useAsyncData<DataOptions | null>('data-options', () => api.getDataOptions(), { default: () => null, getCachedData: cached })
}

/** `GET /api/recorders`, shared under the key `recorders`. */
export function useRecorderList() {
  const api = useApi()
  return useAsyncData<RecorderList | null>('recorders', () => api.listRecorders(), { default: () => null })
}

/** After a dataset is registered, removed or built: the list and the form choices are stale. */
export function refreshDatasets(): Promise<void> {
  return refreshNuxtData(['datasets', 'data-options'])
}

/** `GET /api/capabilities`, shared under the key `data-capabilities` (sources, upload and fetch limits). */
export function useCapabilities() {
  const api = useApi()
  return useAsyncData<Capabilities | null>('data-capabilities', () => api.getCapabilities(), { default: () => null })
}

export interface AgencyRow {
  source: Source
  /** The agency file; null when it could not be read (the row still lists). */
  doc: SourceDoc | null
}

/** Every agency with its file (timezone and formats are only in the file). Key `agencies`. */
export function useAgencies() {
  const api = useApi()
  return useAsyncData<AgencyRow[] | null>(
    'agencies',
    async () => {
      const sources = await api.getSources()
      return Promise.all(sources.map(async (source) => ({ source, doc: await api.getSource(source.name).catch(() => null) })))
    },
    { default: () => null }
  )
}

/** After an agency is saved or deleted: the list, and the source choices of the dataset forms. */
export function refreshAgencies(): Promise<void> {
  return refreshNuxtData(['agencies', 'data-options', 'data-capabilities'])
}
