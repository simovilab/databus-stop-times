<script setup lang="ts">
import { ApiError } from '~/composables/useApi'
import type { RunInfo, RunMetrics, RunSummary, ResultRow } from '~/types/api'

const route = useRoute()
const id = route.params.id as string

useHead({ title: `run ${id} – stoptimes val` })

const api = useApi()
const router = useRouter()

// ── Run state ─────────────────────────────────────────────────────────────────
const run = ref<RunInfo | null>(null)
const loadError = ref<string | null>(null)

// ── Post-run data ─────────────────────────────────────────────────────────────
const metrics = ref<RunMetrics | null>(null)
const resultsSample = ref<ResultRow[]>([])
const metricsError = ref<string | null>(null)

// ── Delete ────────────────────────────────────────────────────────────────────
const deleting = ref(false)
const deleteError = ref<string | null>(null)

// ── Live stream (always call at top level; start() called conditionally) ───────
const stream = useRunStream(id)

const EMPTY_SUMMARY: RunSummary = { ticks: 0, samples_saved: 0, arrivals_saved: 0, results_saved: 0 }

type BadgeColor = 'success' | 'info' | 'warning' | 'error' | 'neutral'
const statusColors: Record<string, BadgeColor> = {
  pending: 'warning',
  running: 'info',
  done: 'success',
  error: 'error'
}

async function loadPostRunData() {
  try {
    const [m, r] = await Promise.all([
      api.getMetrics(id, true),
      api.getResults(id, { limit: 50 })
    ])
    metrics.value = m
    resultsSample.value = r
  } catch {
    metricsError.value = 'Metrics not yet available.'
  }
}

// Watch for stream ending → refresh run info + load metrics
watch(stream.ended, async (isEnded) => {
  if (!isEnded) return
  try {
    run.value = await api.getRun(id)
  } catch { /* ignore */ }
  await loadPostRunData()
})

onMounted(async () => {
  try {
    run.value = await api.getRun(id)
  } catch {
    loadError.value = 'Run not found or API is unreachable.'
    return
  }

  const s = run.value.status
  if (s === 'pending' || s === 'running') {
    stream.start()
  } else if (s === 'done' || s === 'error') {
    // An errored run keeps everything scored before it stopped: show it.
    await loadPostRunData()
  }
})

const { isViewer } = useSession()

async function handleDelete() {
  if (!confirm(`Delete run ${id}? This cannot be undone.`)) return
  deleting.value = true
  deleteError.value = null
  try {
    await api.deleteRun(id)
    await router.push('/validate/runs')
  } catch (e) {
    deleteError.value = e instanceof ApiError && e.status === 403 ? e.message : 'Failed to delete run.'
    deleting.value = false
  }
}

function fmtDate(value: string | number | null): string {
  const d = toDate(value)
  return d ? d.toLocaleString() : '—'
}

function fmtSha(sha: string | null | undefined, dirty: boolean | null | undefined): string {
  if (!sha) return '—'
  const short = sha.slice(0, 10)
  return dirty ? `${short}*` : short
}

const provenance = computed(() => run.value?.provenance ?? null)

/** One line per predictor that failed, with its first reason. */
const predictorFailures = computed(() => {
  const s = run.value?.summary
  return Object.entries(s?.predictor_errors ?? {})
    .filter(([, failed]) => failed > 0)
    .map(([pid, failed]) => {
      const total = s?.predictor_attempts?.[pid]
      const count = total ? `${failed} of ${total}` : `${failed}`
      return `${pid}: ${count} predictions failed. ${s?.predictor_first_error?.[pid] ?? ''}`.trim()
    })
})

// ── Significance (per test family, split into rejected vs n.s.) ────────────
const significanceByTest = computed(() => {
  const rows = metrics.value?.significance ?? []
  const families = new Map<string, { rejected: typeof rows; nsCount: number }>()
  for (const r of rows) {
    const key = r.test
    if (!families.has(key)) families.set(key, { rejected: [], nsCount: 0 })
    const bucket = families.get(key)!
    if (r.reject) bucket.rejected.push(r)
    else bucket.nsCount += 1
  }
  return Array.from(families.entries()).map(([test, v]) => ({ test, ...v }))
})

const hasSignificance = computed(() => (metrics.value?.significance?.length ?? 0) > 0)

function sigWinner(r: { a: string; b: string; diff_mean: number }): { winner: string; loser: string } {
  // diff_mean is a - b; negative means a has lower error (a wins).
  return r.diff_mean <= 0 ? { winner: r.a, loser: r.b } : { winner: r.b, loser: r.a }
}

function testLabel(test: string): string {
  return test === 'diebold_mariano' ? 'Diebold–Mariano' : 'Wilcoxon'
}

// ── Winner (lowest like-for-like MAE) ────────────────────────────────────────────────────
const winner = computed(() => {
  if (!metrics.value || metrics.value.per_predictor.length === 0) return null
  return [...metrics.value.per_predictor].sort((a, b) => rankingMae(a) - rankingMae(b))[0] ?? null
})

// Display reactive status from stream if live, else from run snapshot
const displayStatus = computed(() => {
  if (stream.connected.value || stream.ended.value) return stream.status.value
  return run.value?.status ?? 'pending'
})

const displaySummary = computed(() => {
  if (stream.connected.value || stream.ended.value) return stream.summary.value
  return run.value?.summary ?? EMPTY_SUMMARY
})

const isLive = computed(() =>
  displayStatus.value === 'pending' || displayStatus.value === 'running'
)
const isDone = computed(() => displayStatus.value === 'done')
const isError = computed(() => displayStatus.value === 'error')
</script>

<template>
  <div class="p-3 space-y-3">
    <!-- Header -->
    <div class="flex items-start justify-between gap-4">
      <div>
        <div class="flex items-center gap-3 mb-1">
          <h1 class="text-bright font-bold font-mono truncate max-w-xs" :title="id">
            {{ id }}
          </h1>
          <UBadge
            v-if="run || stream.connected.value"
            :color="statusColors[displayStatus] ?? 'neutral'"
            variant="subtle"
            :label="displayStatus"
          />
          <span v-if="stream.connected.value" class="flex items-center gap-1.5 text-[10px] text-accent border border-accent px-2 py-0.5 tracking-widest uppercase">
            <span class="status-led ok" />live
          </span>
        </div>
        <p v-if="run" class="text-[11px] text-dim">
          source <span class="text-main">{{ run.params.source }}</span> ·
          predictors <span class="text-main">{{ run.params.predictors.join(', ') }}</span> ·
          duration <span class="text-main">{{ run.params.duration }}</span>
          <span v-if="run.started_at"> · started {{ fmtDate(run.started_at) }}</span>
        </p>
      </div>
      <ShellReadOnly v-if="isViewer" what="Deleting a run" />
      <UButton
        v-else
        label="Delete run"
        color="error"
        variant="ghost"
        icon="i-heroicons-trash"
        :loading="deleting"
        @click="handleDelete"
      />
    </div>

    <!-- Load error -->
    <UAlert v-if="loadError" color="error" variant="subtle" :title="loadError" />
    <UAlert v-if="deleteError" color="error" variant="subtle" :title="deleteError" />

    <!-- ── LIVE VIEW ──────────────────────────────────────────────────────── -->
    <template v-if="isLive && run">
      <ConsoleLiveRunPanel
        :status="displayStatus"
        :connected="stream.connected.value"
        :vehicle-count="stream.vehicles.value.length"
      />

      <ConsoleCounterTiles :summary="displaySummary" />

      <ConsoleResultsTicker :results="stream.latestResults.value" :limit="20" />

      <UAlert
        v-if="stream.connectError.value"
        color="warning"
        variant="subtle"
        :title="`Stream: ${stream.connectError.value}`"
      />
    </template>

    <!-- ── DONE VIEW (also an errored run: its results up to the failure) ── -->
    <template v-else-if="(isDone || isError) && run">
      <UAlert
        v-if="isError"
        color="error"
        variant="subtle"
        title="Run ended early"
        :description="`${run.error ?? 'Unknown error'} — showing the results scored before it stopped.`"
      />
      <ConsoleCounterTiles :summary="run.summary ?? EMPTY_SUMMARY" />

      <UAlert v-if="predictorFailures.length > 0" color="warning" variant="subtle" title="Some predictions failed">
        <template #description>
          <p v-for="line in predictorFailures" :key="line" class="break-words">{{ line }}</p>
        </template>
      </UAlert>
      <UAlert v-if="metricsError" color="warning" variant="subtle" :title="metricsError" />

      <ConsoleWinnerSpotlight v-if="winner" :winner="winner" />

      <!-- Headline: MAE with confidence intervals, then error by horizon -->
      <div v-if="metrics" class="grid grid-cols-1 xl:grid-cols-[1.25fr_1fr] gap-3">
        <LazyAnalyticsRunMaeForest :metrics="metrics.per_predictor" />
        <LazyAnalyticsRunHorizonBuckets
          v-if="metrics.horizon_buckets.length > 0"
          :buckets="metrics.horizon_buckets"
        />
      </div>

      <!-- Significance -->
      <div v-if="hasSignificance" class="panel">
        <div class="panel-header"><span class="micro-label">Significance</span></div>
        <div class="px-3 py-2 space-y-3">
          <div v-for="fam in significanceByTest" :key="fam.test">
            <div class="tile-l mb-1">{{ testLabel(fam.test) }}</div>
            <div v-if="fam.rejected.length === 0" class="text-xs text-dim">
              no significant pairs
            </div>
            <div v-else class="space-y-0.5">
              <div
                v-for="(r, i) in fam.rejected"
                :key="`${fam.test}-${r.a}-${r.b}-${i}`"
                class="text-[11px] font-mono"
              >
                <span class="text-accent">{{ sigWinner(r).winner }}</span>
                <span class="text-dim mx-1">▸</span>
                <span class="text-main">{{ sigWinner(r).loser }}</span>
                <span class="text-dim ml-2">p={{ r.p_adjusted.toFixed(3) }}*</span>
              </div>
            </div>
            <div v-if="fam.nsCount > 0" class="text-[11px] text-dim mt-1">
              n.s. pairs: {{ fam.nsCount }}
            </div>
          </div>
        </div>
      </div>

      <!-- Provenance -->
      <div v-if="provenance" class="panel">
        <div class="panel-header"><span class="micro-label">Provenance</span></div>
        <div class="px-3 py-2 grid grid-cols-2 sm:grid-cols-3 gap-x-6">
          <div class="kv-row"><span class="k">stoptimes val SHA</span><span class="v font-mono">{{ fmtSha(provenance.etaval_git_sha, provenance.etaval_dirty) }}</span></div>
          <div class="kv-row"><span class="k">stoptimes SHA</span><span class="v font-mono">{{ fmtSha(provenance.gtfs_eta_git_sha, provenance.gtfs_eta_dirty) }}</span></div>
          <div class="kv-row"><span class="k">Snapshot</span><span class="v">{{ provenance.gtfs_snapshot ?? '—' }}</span></div>
          <div class="kv-row"><span class="k">Seed</span><span class="v">{{ provenance.seed ?? '—' }}</span></div>
          <div class="kv-row"><span class="k">Config hash</span><span class="v font-mono">{{ provenance.source_config_sha256 ? provenance.source_config_sha256.slice(0, 10) : '—' }}</span></div>
          <div class="kv-row"><span class="k">Created</span><span class="v">{{ fmtDate(provenance.created_at ?? null) }}</span></div>
          <div v-for="(sha, pid) in provenance.custom_models ?? {}" :key="pid" class="kv-row"><span class="k">{{ pid }}</span><span class="v font-mono" :title="sha">{{ sha.slice(0, 10) }}</span></div>
        </div>
      </div>

      <!-- Results sample proof -->
      <div v-if="resultsSample.length > 0" class="panel px-3 py-2">
        <span class="micro-label">Result rows (sample)</span>
        <p class="text-xs text-dim mt-1">
          data path verified — {{ resultsSample.length }} rows returned from
          <code class="font-mono">/api/runs/{{ id }}/results?limit=50</code>
        </p>
      </div>

      <!-- Analytics dashboard -->
      <div class="panel">
        <div class="panel-header"><span class="micro-label">Analytics</span></div>
        <div class="p-3">
          <LazyAnalyticsDashboard :run-id="id" />
        </div>
      </div>
    </template>

    <!-- Loading skeleton when run is being fetched for the first time -->
    <template v-else-if="!loadError && !run">
      <div class="space-y-3 animate-pulse">
        <div class="h-24 bg-panel border border-line" />
        <div class="h-48 bg-panel border border-line" />
      </div>
    </template>
  </div>
</template>
