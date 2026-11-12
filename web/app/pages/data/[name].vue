<script setup lang="ts">
// One dataset: its summary, coverage (calendar and table) and the latest diagnosis.
import type { DatasetDetail } from '~/types/api'

const route = useRoute()
const api = useApi()
const now = useNow(60_000)
const name = computed(() => String(route.params.name))
useHead({ title: () => `${name.value} – data – stoptimes studio` })

const { data: options } = useDataOptions()
const staticChoices = computed(() => options.value?.static ?? [])

// Trip matching and the gap width are options of the coverage computation (cached by the server per setting).
const staticName = ref('')
const gap = ref('300')
const gapValue = computed(() => {
  const n = Number(gap.value)
  return Number.isFinite(n) && n > 0 ? n : null
})
const view = ref<'calendar' | 'table'>('calendar')

const { data, error, status, refresh } = useAsyncData<DatasetDetail | null>(
  () => `dataset:${name.value}:${staticName.value}:${gapValue.value ?? 300}`,
  () => api.getDataset(name.value, { static: staticName.value, gap_threshold_s: gapValue.value ?? 300 }),
  { default: () => null, watch: [name, staticName, gapValue] }
)

const d = computed(() => data.value?.dataset ?? null)
const cov = computed(() => data.value?.coverage ?? null)
const days = computed(() => cov.value?.per_day ?? [])
const tables = computed(() => cov.value?.tables ?? [])
const missing = computed(() => cov.value?.missing_required ?? [])
const derived = computed(() => Object.entries(d.value?.derived_from ?? {}))
const isObs = computed(() => d.value?.kind === 'observations')

interface Fact { label: string; value: string; sub?: string }
const facts = computed<Fact[]>(() => {
  const c = cov.value
  if (!c) return []
  const out: Fact[] = []
  if (c.rows != null) out.push({ label: 'rows', value: fmtInt(c.rows) })
  if (c.date_range?.length) out.push({ label: 'first to last', value: `${dayOf(c.date_range[0])} to ${dayOf(c.date_range[c.date_range.length - 1])}` })
  if (c.trips_seen != null) out.push({ label: 'trips seen', value: fmtInt(c.trips_seen) })
  if (c.routes_seen != null) out.push({ label: 'routes seen', value: fmtInt(c.routes_seen) })
  if (c.trips_matched_static) {
    const t = c.trips_matched_static
    out.push({ label: 'trips matched', value: fmtShare(t.share), sub: `${fmtInt(t.matched)} of ${fmtInt(t.total)} in ${data.value?.static ?? 'the schedule'}` })
  }
  if (c.usable_timestamp_share != null) out.push({ label: 'usable timestamps', value: fmtShare(c.usable_timestamp_share) })
  if (c.usable_position_share != null) out.push({ label: 'usable positions', value: fmtShare(c.usable_position_share) })
  if (c.gap_count != null) out.push({ label: 'gaps', value: fmtInt(c.gap_count), sub: c.max_gap_s != null ? `widest ${fmtAgeSeconds(c.max_gap_s)}, over ${fmtAgeSeconds(data.value?.gap_threshold_s)}` : undefined })
  return out
})
</script>

<template>
  <div class="dp">
    <div class="dp__crumb">
      <NuxtLink to="/data" class="text-dim text-[11px] hover:text-main">Sources</NuxtLink>
    </div>

    <UAlert v-if="error && !data" color="error" variant="subtle" class="mb-3"
      :title="error.statusCode === 404 ? `No dataset named ${name}.` : `Could not read ${name}.`" :description="error.message">
      <template #actions><UButton label="Try again" size="xs" variant="outline" @click="() => refresh()" /></template>
    </UAlert>

    <template v-if="d">
      <header class="dp__head">
        <h1 class="dp__title">{{ d.name }}</h1>
        <dl class="dp__meta">
          <div><dt class="tile-l">kind</dt><dd>{{ d.kind }}<template v-if="d.observation_kind"> · {{ d.observation_kind.replace('_', ' ') }}</template></dd></div>
          <div v-if="d.source_id"><dt class="tile-l">source</dt><dd>{{ d.source_id }}</dd></div>
          <div v-if="d.format"><dt class="tile-l">format</dt><dd>{{ d.format }}</dd></div>
          <div><dt class="tile-l">dates</dt><dd>{{ dateRange(d) }}</dd></div>
          <div><dt class="tile-l">rows</dt><dd>{{ fmtInt(d.row_count) }}</dd></div>
          <div><dt class="tile-l">added</dt><dd><time :datetime="d.added_at" :title="fmtStamp(d.added_at)">{{ fmtAgo(d.added_at, now) }}</time></dd></div>
        </dl>
        <p class="dp__loc"><span class="tile-l">location</span> <code>{{ d.location }}</code></p>
        <p v-if="derived.length" class="dp__loc"><span class="tile-l">derived from</span>
          <code>{{ derived.map(([k, v]) => `${k}: ${typeof v === 'object' ? JSON.stringify(v) : v}`).join(', ') }}</code></p>
      </header>
    </template>
    <div v-else-if="!error" class="mb-3" aria-busy="true"><span class="skel w-64" /></div>

    <section class="panel mb-3" aria-labelledby="cv-h">
      <div class="panel-header">
        <h2 id="cv-h" class="micro-label">Coverage</h2>
        <span v-if="data" class="dp__cached">
          {{ data.cached ? 'from cache' : 'computed' }} · <time :datetime="data.computed_at" :title="fmtStamp(data.computed_at)">{{ fmtAgo(data.computed_at, now) }}</time> · took {{ data.compute_seconds.toFixed(1) }} s
        </span>
      </div>

      <div v-if="isObs" class="dp__opts">
        <label class="dp__opt">
          <span class="field-label !mb-1">Match trips against</span>
          <USelect v-model="staticName" size="sm" :items="[{ label: 'None', value: '' }, ...staticChoices.map((s) => ({ label: s, value: s }))]" class="w-full" />
        </label>
        <label class="dp__opt dp__opt--n">
          <span class="field-label !mb-1">Gap over (s)</span>
          <UInput v-model="gap" size="sm" inputmode="decimal" class="w-full" :color="gapValue === null ? 'error' : undefined" :aria-invalid="gapValue === null" />
        </label>
      </div>

      <div v-if="!data && !error" class="p-3" aria-busy="true" aria-label="Computing coverage"><span class="skel w-48" /><p class="mt-2 text-[11px] text-dim">Reading the dataset. This can take a while the first time.</p></div>

      <template v-else-if="cov">
        <dl v-if="facts.length" class="dp__facts">
          <div v-for="f in facts" :key="f.label" class="dp__fact">
            <dt class="tile-l">{{ f.label }}</dt>
            <dd class="dp__fv">{{ f.value }}</dd>
            <dd v-if="f.sub" class="dp__fs">{{ f.sub }}</dd>
          </div>
        </dl>
        <div v-if="tables.length || missing.length" class="dp__tables">
          <p v-if="tables.length"><span class="tile-l">tables</span> {{ tables.join(', ') }}</p>
          <p v-if="missing.length" class="dp__missing"><UIcon name="i-lucide-triangle-alert" class="size-3.5" aria-hidden="true" /> <span class="tile-l">missing required</span> {{ missing.join(', ') }}</p>
        </div>
        <p v-if="cov.note" class="dp__note">{{ cov.note }}</p>

        <template v-if="days.length">
          <div class="dp__toggle" role="group" aria-label="Coverage view">
            <button type="button" class="chip" :class="{ on: view === 'calendar' }" :aria-pressed="view === 'calendar'" @click="view = 'calendar'">calendar</button>
            <button type="button" class="chip" :class="{ on: view === 'table' }" :aria-pressed="view === 'table'" @click="view = 'table'">table</button>
            <span class="dp__days">{{ days.length }} {{ days.length === 1 ? 'day' : 'days' }}, UTC</span>
          </div>
          <LazyDataCoverageHeatmap v-if="view === 'calendar'" :per-day="days" />
          <LazyDataCoverageTable v-else :per-day="days" />
        </template>
        <p v-else class="dp__none">The API reported no per-day counts for this dataset.</p>
      </template>
    </section>

    <DataDiagnosisPanel v-if="d" :dataset="d" :static-choices="staticChoices" />
  </div>
</template>

<style scoped>
.dp { padding: 12px; }
.dp__crumb { margin-bottom: 8px; }
.dp__head { margin-bottom: 14px; }
.dp__title { font-size: 16px; color: var(--color-bright); overflow-wrap: anywhere; margin-bottom: 8px; }
.dp__meta { display: flex; flex-wrap: wrap; gap: 8px 28px; font-size: 12px; color: var(--color-main); }
.dp__meta dd { margin-top: 2px; }
.dp__loc { margin-top: 8px; font-size: 11px; color: var(--color-main); overflow-wrap: anywhere; }
.dp__loc code { color: var(--color-bright); margin-left: 6px; }
.dp__cached { font-size: 10px; color: var(--color-dim); }
.dp__opts { display: flex; flex-wrap: wrap; gap: 10px 16px; padding: 10px; border-bottom: 1px solid var(--color-hair); }
.dp__opt { flex: 1 1 14rem; max-width: 22rem; min-width: 0; }
.dp__opt--n { flex: 0 0 8rem; }
.dp__facts { display: grid; grid-template-columns: repeat(auto-fill, minmax(10rem, 1fr)); gap: 1px; background: var(--color-hair); border-bottom: 1px solid var(--color-line); }
.dp__fact { background: var(--color-panel); padding: 10px 12px; min-width: 0; }
.dp__fv { margin-top: 4px; font-size: 16px; color: var(--color-bright); font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.dp__fs { margin-top: 2px; font-size: 10px; color: var(--color-dim); }
.dp__tables { padding: 8px 12px; font-size: 11px; color: var(--color-main); border-bottom: 1px solid var(--color-hair); overflow-wrap: anywhere; }
.dp__tables .tile-l { margin-right: 6px; }
.dp__missing { display: flex; gap: 6px; align-items: center; color: var(--color-warn); margin-top: 3px; }
.dp__note { padding: 8px 12px; font-size: 11px; color: var(--color-main); border-left: 2px solid var(--color-warn); margin: 8px 12px 0; }
.dp__toggle { display: flex; align-items: center; gap: 6px; padding: 10px 12px 0; }
.dp__days { margin-left: auto; font-size: 10px; color: var(--color-dim); }
.dp__none { padding: 16px 12px; font-size: 12px; color: var(--color-dim); }
</style>
