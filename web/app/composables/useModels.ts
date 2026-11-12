import type { NuxtApp } from '#app'
import type { ModelDetail, ModelList, PinList, TrainingCurve } from '~/types/api'

// Navigation paints from what is already loaded; only an explicit refresh goes back
// to the server. The Models parent page keeps `models` and `pins` mounted while
// you move between the list, a card and the pins, so the cache survives.
function cached<T>(key: string, nuxtApp: NuxtApp, ctx: { cause: string }): T | undefined {
  if (ctx.cause === 'refresh:manual' || ctx.cause === 'refresh:hook') return undefined
  return (nuxtApp.payload.data[key] as T | undefined) ?? undefined
}

/** `GET /api/models`, shared under the key `models`. `reload()` asks the registry to re-scan. */
export function useModelList() {
  const api = useApi()
  let force = false
  const res = useAsyncData<ModelList | null>('models', () => api.listModels({ refresh: force }), {
    default: () => null,
    getCachedData: cached
  })
  async function reload() {
    force = true
    try {
      await res.refresh()
    } finally {
      force = false
    }
  }
  return { ...res, reload }
}

/** `GET /api/pins` for every source, shared under the key `pins`; pages filter by source. */
export function usePinList() {
  const api = useApi()
  return useAsyncData<PinList | null>('pins', () => api.listPins(), { default: () => null, getCachedData: cached })
}

/** `GET /api/models/{id}`, one key per artifact. */
export function useModelDetail(id: MaybeRefOrGetter<string>) {
  const api = useApi()
  return useAsyncData<ModelDetail | null>(() => `model:${toValue(id)}`, () => api.getModel(toValue(id)), {
    default: () => null,
    getCachedData: cached
  })
}

/** `GET /api/models/{id}/curve`: the loss curve saved with the model, or null when it has none. */
export function useModelCurve(id: MaybeRefOrGetter<string>) {
  const api = useApi()
  return useAsyncData<TrainingCurve | null>(
    () => `model-curve:${toValue(id)}`,
    () => api.getModelCurve(toValue(id)).then((r) => r.curve).catch(() => null),
    { default: () => null, getCachedData: cached }
  )
}

/** After a promote or rollback: everything that shows pins is out of date. */
export async function refreshModelsAndPins(): Promise<void> {
  await refreshNuxtData(['models', 'pins'])
}
