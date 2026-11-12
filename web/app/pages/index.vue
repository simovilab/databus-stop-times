<script setup lang="ts">
// Overview: what is happening now and what happened last. Quiet; no charts.
import type { Job, RunInfo } from '~/types/api'

useHead({ title: 'overview – stoptimes studio' })

const api = useApi()
const now = useNow(1000)
const health = useState<boolean | null>('api-health', () => null)
const { jobs: active } = useActiveJobs()

const { me, isViewer } = useSession()
const { data: caps } = useAsyncData('capabilities', () => api.getCapabilities())
const { data: recent, refresh: refreshRecent } = useAsyncData<Job[]>('jobs:recent', () => api.listJobs({ limit: 8 }), { default: () => [] })
const { data: runs, error: runsError, refresh: refreshRuns } = useAsyncData<RunInfo[]>('runs', () => api.getRuns(), { default: () => [] })

useVisibleInterval(() => Promise.all([refreshRecent(), refreshRuns()]), 5000, { immediate: false })

const finished = computed(() => recent.value.filter((j) => isTerminal(j.state)).slice(0, 6))
const liveRuns = computed(() => runs.value.filter((r) => r.status === 'running' || r.status === 'pending'))
const lastDone = computed(() =>
  [...runs.value]
    .filter((r) => r.status === 'done')
    .sort((a, b) => (toDate(b.ended_at ?? b.started_at)?.getTime() ?? 0) - (toDate(a.ended_at ?? a.started_at)?.getTime() ?? 0))[0] ?? null
)
const available = computed(() => (caps.value?.jobs ?? []).filter((k) => k.available).length)
const missingExtras = computed(() => Object.entries(caps.value?.extras ?? {}).filter(([, ok]) => !ok).map(([k]) => k))
</script>

<template>
  <div class="ov">
    <h1 class="sr-only">Overview</h1>
    <!-- One line of system state -->
    <section class="ov__strip" aria-label="System">
      <span class="ov__cell">
        <span :class="health === null ? 'status-led idle' : health ? 'status-led ok' : 'status-led err'" aria-hidden="true" />
        API {{ health === null ? 'checking' : health ? 'online' : 'offline' }}
      </span>
      <span v-if="me" class="ov__cell"><span class="tile-l">user</span> {{ me.name }} ({{ me.role }})</span>
      <span v-if="caps" class="ov__cell"><span class="tile-l">job kinds</span> {{ available }} of {{ caps.jobs.length }} available</span>
      <span v-if="missingExtras.length" class="ov__cell"><span class="tile-l">not installed</span> {{ missingExtras.join(', ') }}</span>
    </section>

    <div class="ov__grid">
      <div class="ov__col">
        <section class="panel" aria-labelledby="ov-now">
          <div class="panel-header">
            <h2 id="ov-now" class="micro-label">Running now</h2>
            <NuxtLink to="/jobs" class="ov__more">All jobs</NuxtLink>
          </div>
          <JobsTable v-if="active.length" :jobs="active" :now="now" compact />
          <p v-else class="ov__empty">No jobs running.<template v-if="!isViewer"> <NuxtLink to="/jobs?new=1" class="text-accent hover:underline">Start a job</NuxtLink></template></p>

          <div class="ov__sub">
            <span class="micro-label">Live validation runs</span>
          </div>
          <p v-if="runsError" class="ov__empty">Could not read validation runs.</p>
          <ul v-else-if="liveRuns.length" class="ov__runs">
            <li v-for="r in liveRuns" :key="r.id">
              <NuxtLink :to="`/validate/runs/${r.id}`" class="ov__run">
                <span class="status-led live" aria-hidden="true" />
                <span class="text-bright truncate">{{ r.id }}</span>
                <span class="text-dim ml-auto">{{ r.status }} · {{ r.params.source }} · {{ r.summary?.results_saved?.toLocaleString() ?? 0 }} scored</span>
              </NuxtLink>
            </li>
          </ul>
          <p v-else class="ov__empty">No live runs. <NuxtLink to="/validate" class="text-accent hover:underline">Start one in Validate</NuxtLink></p>
        </section>

        <section class="panel" aria-labelledby="ov-recent">
          <div class="panel-header">
            <h2 id="ov-recent" class="micro-label">Recently finished jobs</h2>
          </div>
          <JobsTable v-if="finished.length" :jobs="finished" :now="now" compact />
          <p v-else class="ov__empty">Nothing has finished yet.</p>
        </section>
      </div>

      <div class="ov__col">
        <LazyOverviewDataTile />
        <LazyOverviewTrainTile />
        <LazyOverviewModelsTile />
        <LazyOverviewLatestResult v-if="lastDone" :run="lastDone" />
        <section v-else class="panel">
          <div class="panel-header"><h2 class="micro-label">Latest validation result</h2></div>
          <p class="ov__empty">No finished validation run yet.</p>
        </section>
      </div>
    </div>
  </div>
</template>

<style scoped>
.ov { padding: 12px; }
.ov__strip {
  display: flex; flex-wrap: wrap; gap: 6px 24px; align-items: center;
  padding: 0 2px 12px; margin-bottom: 12px; border-bottom: 1px solid var(--color-hair);
  font-size: 11px; color: var(--color-main);
}
.ov__cell { display: inline-flex; align-items: center; gap: 8px; }
.ov__grid { display: grid; gap: 12px; grid-template-columns: minmax(0, 1fr); }
@media (min-width: 1024px) { .ov__grid { grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); align-items: start; } }
.ov__col { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
.ov__more { display: inline-block; padding: 4px 0; margin-block: -4px; font-size: 11px; color: var(--color-accent); }
.ov__more:hover { text-decoration: underline; text-underline-offset: 3px; }
.ov__sub { padding: 7px 10px; border-top: 1px solid var(--color-line); border-bottom: 1px solid var(--color-hair); }
.ov__empty { padding: 12px 10px; font-size: 11px; color: var(--color-dim); }
.ov__runs { list-style: none; margin: 0; padding: 0; }
.ov__run { display: flex; align-items: center; gap: 8px; padding: 7px 10px; font-size: 11px; border-bottom: 1px solid var(--color-hair); min-width: 0; }
.ov__run:hover { background: var(--color-raise); }
</style>
