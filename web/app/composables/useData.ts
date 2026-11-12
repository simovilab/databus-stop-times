import type { NuxtApp } from '#app'
import type { DataOptions, DatasetList, RecorderList } from '~/types/api'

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
