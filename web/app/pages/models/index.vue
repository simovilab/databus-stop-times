<script setup lang="ts">
// The registry: every readable model, filterable by family, source and id.
import type { ModelSummary } from '~/types/api'

useHead({ title: 'models – stoptimes studio' })

const route = useRoute()
const router = useRouter()
const now = useNow(60_000)
const { data, error, status, reload } = useModelList()

type SortKey = 'mae' | 'created'
const q = (k: string) => (typeof route.query[k] === 'string' ? (route.query[k] as string) : '')

const family = ref(q('family'))
const source = ref(q('source'))
const text = ref(q('q'))
const sort = ref<SortKey>(q('sort') === 'mae' ? 'mae' : 'created')

watch([family, source, text, sort], () => {
  router.replace({
    query: {
      ...route.query,
      family: family.value || undefined,
      source: source.value || undefined,
      q: text.value.trim() || undefined,
      sort: sort.value === 'created' ? undefined : sort.value
    }
  })
})

const ALL = '__all__'
const models = computed<ModelSummary[]>(() => data.value?.models ?? [])
const families = computed(() => [...new Set(models.value.map((m) => m.family))].sort())
const sources = computed(() => [...new Set(models.value.map((m) => m.source_id).filter((s): s is string => !!s))].sort())
const sourceItems = computed(() => [{ label: 'All sources', value: ALL }, ...sources.value.map((s) => ({ label: s, value: s }))])
const sourceModel = computed({
  get: () => source.value || ALL,
  set: (v: string) => (source.value = v === ALL ? '' : v)
})

const shown = computed(() => {
  const needle = text.value.trim().toLowerCase()
  const rows = models.value.filter(
    (m) =>
      (!family.value || m.family === family.value) &&
      (!source.value || m.source_id === source.value) &&
      (!needle || m.artifact_id.toLowerCase().includes(needle))
  )
  const byCreated = (a: ModelSummary, b: ModelSummary) => Date.parse(b.created) - Date.parse(a.created)
  return sort.value === 'mae'
    ? [...rows].sort((a, b) => (a.metric ?? Infinity) - (b.metric ?? Infinity) || byCreated(a, b))
    : [...rows].sort(byCreated)
})
const filtered = computed(() => !!(family.value || source.value || text.value.trim()))
const firstLoad = computed(() => !data.value && status.value === 'pending')

const reloading = ref(false)
async function onReload() {
  reloading.value = true
  await reload()
  reloading.value = false
}

function clearFilters() {
  family.value = ''
  source.value = ''
  text.value = ''
}
</script>

<template>
  <div class="ml">
    <div class="ml__head">
      <h1 class="sec-h flex-1 !my-0">Models</h1>
      <UButton label="Refresh" icon="i-lucide-refresh-cw" size="xs" color="neutral" variant="outline" :loading="reloading" @click="onReload" />
    </div>

    <!-- Registry line: always one line high, so nothing moves when it arrives. -->
    <p class="ml__reg">
      <template v-if="data">
        <span><span class="text-main">{{ data.registry.kind === 'mlflow' ? 'MLflow' : 'Directory' }}</span> registry at</span>
        <span class="ml__uri" :title="data.registry.uri">{{ data.registry.uri }}</span>
        <span v-if="!data.registry.can_promote" class="ml__reason">
          Promote and rollback are not available here{{ data.registry.reason ? `: ${data.registry.reason}` : '.' }}
        </span>
      </template>
      <span v-else-if="firstLoad" class="skel w-64" aria-hidden="true" />
    </p>

    <UAlert
      v-if="error && !data"
      color="error"
      variant="subtle"
      title="Could not read the model registry."
      :description="error.message"
      class="mb-3"
    >
      <template #actions><UButton label="Try again" size="xs" variant="outline" @click="onReload" /></template>
    </UAlert>

    <div v-if="data?.models.length || firstLoad" class="ml__filters">
      <div class="flex flex-wrap gap-1" role="group" aria-label="Filter by family">
        <button type="button" class="chip" :class="{ on: !family }" :aria-pressed="!family" @click="family = ''">all families</button>
        <button
          v-for="f in families"
          :key="f"
          type="button"
          class="chip"
          :class="{ on: family === f }"
          :aria-pressed="family === f"
          @click="family = family === f ? '' : f"
        >
          {{ f }}
        </button>
      </div>
      <div class="ml__controls">
        <USelect v-if="sources.length > 1" v-model="sourceModel" :items="sourceItems" size="xs" class="w-40" aria-label="Filter by source" />
        <UInput v-model="text" size="xs" icon="i-lucide-search" placeholder="Find by id" class="w-48" aria-label="Find a model by id" />
        <div class="flex gap-1" role="group" aria-label="Sort">
          <button type="button" class="chip" :class="{ on: sort === 'created' }" :aria-pressed="sort === 'created'" @click="sort = 'created'">newest</button>
          <button type="button" class="chip" :class="{ on: sort === 'mae' }" :aria-pressed="sort === 'mae'" @click="sort = 'mae'">lowest MAE</button>
        </div>
      </div>
    </div>

    <div v-if="firstLoad" class="panel" aria-busy="true" aria-label="Loading models">
      <table class="rtable">
        <tbody>
          <tr v-for="i in 6" :key="i"><td colspan="6"><span class="skel" :style="{ width: `${40 + ((i * 17) % 45)}%` }" /></td></tr>
        </tbody>
      </table>
    </div>

    <div v-else-if="shown.length" class="panel overflow-x-auto">
      <table class="rtable" aria-label="Models">
        <thead>
          <tr>
            <th scope="col">Artifact</th>
            <th scope="col" class="hidden sm:table-cell">Family</th>
            <th scope="col" class="hidden md:table-cell">Scope</th>
            <th scope="col" class="num" :aria-sort="sort === 'mae' ? 'ascending' : undefined">Test MAE</th>
            <th scope="col" class="hidden sm:table-cell" :aria-sort="sort === 'created' ? 'descending' : undefined">Created</th>
            <th scope="col" class="hidden lg:table-cell">Pinned as</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="m in shown" :key="m.artifact_id" class="cursor-pointer" @click="router.push(`/models/${encodeURIComponent(m.artifact_id)}`)">
            <td class="ml__id">
              <div class="flex items-center gap-2 min-w-0">
              <NuxtLink :to="`/models/${encodeURIComponent(m.artifact_id)}`" class="ml__link" @click.stop>{{ m.artifact_id }}</NuxtLink>
              <span v-if="m.pinned_as.length" class="ml__pinned" :title="m.pinned_as.map(pinRefLabel).join(', ')">
                <UIcon name="i-lucide-pin" class="size-2.5" aria-hidden="true" /> {{ m.pinned_as.length }}
                <span class="sr-only">pins</span>
              </span>
              </div>
            </td>
            <td class="hidden sm:table-cell text-main">{{ m.family }}</td>
            <td class="hidden md:table-cell text-dim">{{ scopeLabel(m) }}</td>
            <td class="num" :class="m.metric === null ? 'text-dim' : 'text-bright'">{{ fmtMae(m.metric) }}</td>
            <td class="hidden sm:table-cell text-dim whitespace-nowrap">
              <time :datetime="m.created" :title="fmtStamp(m.created)">{{ fmtAgo(m.created, now) }}</time>
            </td>
            <td class="hidden lg:table-cell"><ModelsPinChips :pins="m.pinned_as" /></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-else-if="data && filtered" class="ml__empty">
      <p>No model matches these filters.</p>
      <button type="button" class="text-accent hover:underline mt-2" @click="clearFilters">Clear filters</button>
    </div>

    <div v-else-if="data" class="ml__empty">
      <p class="text-bright">No models in this registry yet.</p>
      <p class="mt-2 max-w-[60ch]">
        A model appears here once a training run saves it to the registry. Each one keeps its card:
        what it was trained on, its features and how it scored at each prediction horizon.
      </p>
    </div>

    <details v-if="data?.skipped.length" class="ml__skipped">
      <summary>{{ data.skipped.length }} {{ data.skipped.length === 1 ? 'artifact' : 'artifacts' }} could not be read</summary>
      <ul>
        <li v-for="s in data.skipped" :key="s">{{ s }}</li>
      </ul>
    </details>
  </div>
</template>

<style scoped>
.ml { padding: 12px; }
.ml__head { display: flex; align-items: center; gap: 12px; margin-bottom: 8px; }
.ml__reg {
  display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px;
  min-height: 18px; margin-bottom: 12px; font-size: 11px; color: var(--color-dim);
}
.ml__uri { color: var(--color-dim); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: min(60ch, 100%); }
.ml__reason { flex-basis: 100%; color: var(--color-main); }
.ml__filters { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 16px; margin-bottom: 10px; min-height: 26px; }
.ml__controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.ml__id { max-width: 0; width: 40%; }
@media (max-width: 640px) { .ml__id { width: 70%; } }
.ml__link { display: block; min-width: 0; color: var(--color-bright); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ml__link:hover { color: var(--color-accent); }
@media (min-width: 1024px) { .ml__pinned { display: none !important; } }
.ml__pinned { display: inline-flex; align-items: center; gap: 3px; font-size: 10px; color: var(--color-accent); }
.ml__empty { padding: 48px 4px; font-size: 12px; line-height: 1.7; color: var(--color-dim); }
.ml__skipped { margin-top: 14px; font-size: 11px; color: var(--color-dim); }
.ml__skipped summary { cursor: pointer; width: fit-content; }
.ml__skipped summary:hover { color: var(--color-main); }
.ml__skipped ul { margin: 6px 0 0; padding-left: 16px; list-style: square; line-height: 1.7; }
</style>
