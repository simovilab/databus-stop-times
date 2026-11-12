import type { NuxtApp } from '#app'
import type { ExperimentList, TrainDatasets, TrainOptions } from '~/types/api'

// Same rule as useModels: navigation paints from what is loaded; only a refresh asks again.
function cached<T>(key: string, nuxtApp: NuxtApp, ctx: { cause: string }): T | undefined {
  if (ctx.cause === 'refresh:manual' || ctx.cause === 'refresh:hook') return undefined
  return (nuxtApp.payload.data[key] as T | undefined) ?? undefined
}

/** `GET /api/experiments`, shared under the key `experiments`. */
export function useExperimentList() {
  const api = useApi()
  return useAsyncData<ExperimentList | null>('experiments', () => api.listExperiments(), {
    default: () => null,
    getCachedData: cached
  })
}

/** `GET /api/train/options`, shared under the key `train-options`. */
export function useTrainOptions() {
  const api = useApi()
  return useAsyncData<TrainOptions | null>('train-options', () => api.getTrainOptions(), {
    default: () => null,
    getCachedData: cached
  })
}

/** `GET /api/train/datasets`: the frames an experiment can train on. Asked again on every visit, since builds add datasets. */
export function useTrainDatasets() {
  const api = useApi()
  return useAsyncData<TrainDatasets | null>('train-datasets', () => api.getTrainDatasets(), {
    default: () => null,
    lazy: true
  })
}
