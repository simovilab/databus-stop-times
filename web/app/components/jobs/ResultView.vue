<script setup lang="ts">
import type { BuildResult, DiagnoseResult, TrainResult } from '~/types/api'
// A job's result: plain numbers and words as rows, nested parts folded away
// (open one to read its JSON). Empty parts ({} / []) are listed as "none".
const props = defineProps<{ result: Record<string, unknown>; kind?: string }>()

function isEmpty(v: unknown): boolean {
  return v == null || (Array.isArray(v) ? v.length === 0 : typeof v === 'object' && Object.keys(v as object).length === 0)
}
function fmt(v: unknown): string {
  if (typeof v === 'number') return Number.isInteger(v) ? v.toLocaleString() : v.toPrecision(4)
  if (v == null) return '—'
  return String(v)
}
function label(k: string): string {
  return k.replace(/_/g, ' ')
}

// A training run: the model it made, its headline error, and the other metrics as a table.
const train = computed(() => {
  const r = props.result as Partial<TrainResult>
  if (props.kind !== 'train.run' || typeof r.artifact_id !== 'string') return null
  const metrics = Object.entries(r.metrics ?? {}).filter(([k]) => k !== 'test_mae_seconds')
  return { id: r.artifact_id, family: String(r.family ?? '—'), mae: r.metrics?.test_mae_seconds ?? null, metrics }
})

// A diagnosis: the verdict with its severity, and the findings counted per severity.
const diagnose = computed(() => {
  const r = props.result as Partial<DiagnoseResult>
  if (props.kind !== 'data.diagnose' || typeof r.dataset !== 'string' || !r.verdict_severity) return null
  const counts = (['blocker', 'degraded', 'info'] as const).map((s) => ({ severity: s, n: r.counts?.[s] ?? 0 }))
  return { dataset: r.dataset, verdict: String(r.verdict ?? '—'), meta: SEVERITY_META[r.verdict_severity], counts }
})

// A build: what was read, what was written, and the dataset it was registered as.
const build = computed(() => {
  const r = props.result as Partial<BuildResult>
  if ((props.kind !== 'data.arrivals' && props.kind !== 'data.frame') || typeof r.out !== 'string') return null
  const counts = (['observations', 'arrivals', 'rows', 'labeled_rows', 'train_rows', 'val_rows', 'train_days', 'val_days'] as const)
    .filter((k) => typeof r[k] === 'number')
    .map((k) => [k, r[k] as number] as const)
  const methods = Object.entries(r.by_method ?? {})
  return { source: r.source ?? '—', out: r.out, registered: r.registered ?? null, counts, methods }
})

const scalars = computed(() =>
  Object.entries(props.result).filter(([, v]) => v === null || typeof v !== 'object' || isEmpty(v))
)
const nested = computed(() =>
  Object.entries(props.result).filter(([, v]) => v !== null && typeof v === 'object' && !isEmpty(v))
)
</script>

<template>
  <div v-if="diagnose">
    <div class="kv-row"><span class="k">dataset</span><span class="v"><NuxtLink :to="datasetHref(diagnose.dataset)" class="text-accent hover:underline">{{ diagnose.dataset }}</NuxtLink></span></div>
    <div class="kv-row">
      <span class="k">verdict</span>
      <span class="v rv__verdict" :class="`rv__${diagnose.meta.tone}`"><UIcon :name="diagnose.meta.icon" class="size-3.5" aria-hidden="true" /><b>{{ diagnose.meta.label }}</b> {{ diagnose.verdict }}</span>
    </div>
    <div v-for="c in diagnose.counts" :key="c.severity" class="kv-row"><span class="k">{{ SEVERITY_META[c.severity].label.toLowerCase() }} findings</span><span class="v">{{ c.n }}</span></div>
    <div class="kv-row"><span class="k">report</span><span class="v"><NuxtLink :to="datasetHref(diagnose.dataset)" class="text-accent hover:underline">Open in Data</NuxtLink></span></div>
  </div>
  <div v-else-if="build">
    <div v-if="build.registered" class="kv-row"><span class="k">registered</span><span class="v"><NuxtLink :to="datasetHref(build.registered)" class="text-accent hover:underline">{{ build.registered }}</NuxtLink></span></div>
    <div class="kv-row"><span class="k">source</span><span class="v">{{ build.source }}</span></div>
    <div v-for="[k, v] in build.counts" :key="k" class="kv-row"><span class="k">{{ label(k) }}</span><span class="v">{{ fmt(v) }}</span></div>
    <div class="kv-row"><span class="k">file</span><span class="v rv__path" :title="build.out">{{ build.out }}</span></div>
    <table v-if="build.methods.length" class="rtable rv__metrics">
      <thead><tr><th scope="col">Arrival method</th><th scope="col" class="num">Rows</th></tr></thead>
      <tbody><tr v-for="[k, v] in build.methods" :key="k"><td class="text-main">{{ label(k) }}</td><td class="num">{{ fmt(v) }}</td></tr></tbody>
    </table>
  </div>
  <div v-else-if="train">
    <div class="kv-row"><span class="k">model</span><span class="v"><NuxtLink :to="`/models/${encodeURIComponent(train.id)}`" class="text-accent hover:underline">{{ train.id }}</NuxtLink></span></div>
    <div class="kv-row"><span class="k">family</span><span class="v">{{ train.family }}</span></div>
    <div class="kv-row"><span class="k">test MAE</span><span class="v text-bright">{{ fmtMae(train.mae) }}</span></div>
    <table v-if="train.metrics.length" class="rtable rv__metrics">
      <thead><tr><th scope="col">Other metrics</th><th scope="col" class="num">Value</th></tr></thead>
      <tbody>
        <tr v-for="[k, v] in train.metrics" :key="k"><td class="text-main">{{ label(k) }}</td><td class="num">{{ fmt(v) }}</td></tr>
      </tbody>
    </table>
  </div>
  <div v-else>
    <div v-for="[k, v] in scalars" :key="k" class="kv-row">
      <span class="k">{{ label(k) }}</span>
      <span class="v">{{ isEmpty(v) && typeof v === 'object' ? 'none' : fmt(v) }}</span>
    </div>
    <details v-for="[k, v] in nested" :key="k" class="rv">
      <summary class="rv__sum">
        <UIcon name="i-lucide-chevron-right" class="rv__chev size-3" aria-hidden="true" />
        {{ label(k) }}
        <span class="rv__n">{{ Array.isArray(v) ? `${v.length} items` : `${Object.keys(v as object).length} keys` }}</span>
      </summary>
      <pre class="rv__json">{{ JSON.stringify(v, null, 2) }}</pre>
    </details>
  </div>
</template>

<style scoped>
.rv__metrics { margin-top: 8px; }
.rv__verdict { display: inline-flex; gap: 6px; align-items: baseline; text-align: right; overflow-wrap: anywhere; }
.rv__verdict b { font-weight: 400; text-transform: uppercase; letter-spacing: 0.08em; font-size: 10px; }
.rv__err { color: var(--color-err); }
.rv__warn { color: var(--color-warn); }
.rv__path { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; direction: rtl; text-align: right; }
.rv { border-bottom: 1px solid var(--color-hair); }
.rv:last-child { border-bottom: none; }
.rv__sum {
  display: flex; align-items: center; gap: 6px; padding: 5px 0; cursor: pointer; list-style: none;
  font-size: 10px; letter-spacing: 0.06em; text-transform: uppercase; color: var(--color-dim);
}
.rv__sum::-webkit-details-marker { display: none; }
.rv__sum:hover { color: var(--color-main); }
.rv__chev { transition: transform 0.15s; }
.rv[open] .rv__chev { transform: rotate(90deg); }
.rv__n { margin-left: auto; text-transform: none; letter-spacing: 0; }
.rv__json { margin: 0 0 8px; padding: 8px; max-height: 280px; overflow: auto; font-size: 10.5px; line-height: 1.55; background: var(--color-void); border: 1px solid var(--color-hair); color: var(--color-main); }
</style>
