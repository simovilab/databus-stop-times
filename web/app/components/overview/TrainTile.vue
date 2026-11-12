<script setup lang="ts">
// Overview: saved experiments and the last training run.
import type { Job } from '~/types/api'

const api = useApi()
const now = useNow(60_000)
const { data: list, error } = useExperimentList()
const { data: runs } = useAsyncData<Job[]>('jobs:train.last', () => api.listJobs({ kind: 'train.run', limit: 5 }), { default: () => [] })

const last = computed(() => runs.value[0] ?? null)
const lastMae = computed(() => {
  const m = (last.value?.result as { metrics?: Record<string, number | null> } | null | undefined)?.metrics?.test_mae_seconds
  return typeof m === 'number' ? m : null
})
</script>

<template>
  <section class="panel" aria-labelledby="ov-train">
    <div class="panel-header">
      <h2 id="ov-train" class="micro-label">Train</h2>
      <NuxtLink to="/train" class="tt__more">Experiments</NuxtLink>
    </div>
    <p v-if="error && !list" class="tt__empty">Could not read the saved experiments.</p>
    <dl v-else class="tt__tiles">
      <div class="tt__tile">
        <dt class="tile-l">experiments</dt>
        <dd class="tile-v">{{ list ? list.experiments.length : '' }}<span v-if="!list" class="skel w-8 h-4" /></dd>
      </div>
      <div class="tt__tile">
        <dt class="tile-l">last training run</dt>
        <dd class="tile-v">
          <template v-if="last">{{ fmtMae(lastMae) }}</template>
          <template v-else>—</template>
        </dd>
        <dd v-if="last" class="tt__sub">
          <NuxtLink :to="`/jobs/${last.id}`">{{ (last.config as { experiment?: string }).experiment }}</NuxtLink>
          · {{ last.state }} {{ fmtAgo(last.finished_at ?? last.started_at ?? last.created_at, now) }}
        </dd>
        <dd v-else class="tt__sub">none yet</dd>
      </div>
    </dl>
  </section>
</template>

<style scoped>
.tt__more { display: inline-block; padding: 4px 0; margin-block: -4px; font-size: 11px; color: var(--color-accent); }
.tt__more:hover { text-decoration: underline; text-underline-offset: 3px; }
.tt__empty { padding: 12px 10px; font-size: 11px; color: var(--color-dim); }
.tt__tiles { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1px; background: var(--color-hair); }
.tt__tile { background: var(--color-panel); padding: 10px 12px; min-width: 0; min-height: 72px; display: flex; flex-direction: column; gap: 4px; }
.tt__sub { font-size: 10px; color: var(--color-dim); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tt__sub a:hover { color: var(--color-main); }
</style>
