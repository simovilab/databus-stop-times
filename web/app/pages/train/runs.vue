<script setup lang="ts">
// Training jobs (kind train.run), refreshed the way the jobs list is.
import type { Job } from '~/types/api'

useHead({ title: 'training runs – stoptimes studio' })

const api = useApi()
const router = useRouter()
const now = useNow(1000)
const { data: jobs, error, status, refresh } = useAsyncData<Job[]>(
  'jobs:train.run',
  () => api.listJobs({ kind: 'train.run', limit: 200 }),
  { default: () => [] }
)
useVisibleInterval(() => refresh(), 2000, { immediate: false })

function mae(j: Job): number | null {
  const m = (j.result as { metrics?: Record<string, number | null> } | null | undefined)?.metrics?.test_mae_seconds
  return typeof m === 'number' ? m : null
}
const experimentOf = (j: Job) => String((j.config as { experiment?: unknown }).experiment ?? '—')
</script>

<template>
  <div class="p-3">
    <div class="flex flex-wrap items-center gap-3 mb-3">
      <h1 class="sec-h flex-1 !my-0">Training runs</h1>
    </div>

    <UAlert v-if="error" color="error" variant="subtle" title="Could not load training runs." :description="error.message" class="mb-3" />

    <div v-if="jobs.length" class="panel overflow-x-auto">
      <table class="rtable" aria-label="Training runs">
        <thead>
          <tr>
            <th scope="col">State</th>
            <th scope="col">Experiment</th>
            <th scope="col" class="hidden lg:table-cell">Started by</th>
            <th scope="col" class="hidden sm:table-cell">Started</th>
            <th scope="col" class="num">Duration</th>
            <th scope="col" class="num">Test MAE</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="j in jobs" :key="j.id" class="cursor-pointer" @click="router.push(`/jobs/${j.id}`)">
            <td><JobsStateBadge :state="j.state" /></td>
            <td class="min-w-0">
              <NuxtLink :to="`/jobs/${j.id}`" class="tr__name" @click.stop>{{ experimentOf(j) }}</NuxtLink>
              <span class="tr__id">{{ shortJobId(j.id) }}</span>
            </td>
            <td class="hidden lg:table-cell text-dim">{{ j.started_by }}</td>
            <td class="hidden sm:table-cell text-dim whitespace-nowrap">
              <time :datetime="j.started_at ?? j.created_at" :title="fmtStamp(j.started_at ?? j.created_at)">{{ fmtAgo(j.started_at ?? j.created_at, now) }}</time>
            </td>
            <td class="num whitespace-nowrap" :class="isTerminal(j.state) ? 'text-main' : 'text-bright'">{{ fmtDuration(jobDurationMs(j, now)) }}</td>
            <td class="num" :class="mae(j) === null ? 'text-dim' : 'text-bright'">{{ fmtMae(mae(j)) }}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-else-if="status !== 'pending' && !error" class="tr__empty">
      <p class="text-bright">No training runs yet.</p>
      <p class="mt-2 max-w-[60ch]">Run a saved experiment from the Experiments tab. Each run is a job with its own log.</p>
      <UButton label="Experiments" size="xs" variant="outline" color="neutral" to="/train" class="mt-4" />
    </div>
  </div>
</template>

<style scoped>
.tr__name { color: var(--color-bright); }
.tr__name:hover { text-decoration: underline; text-underline-offset: 3px; text-decoration-color: var(--color-ref); }
.tr__id { margin-left: 8px; color: var(--color-dim); font-size: 10px; }
.tr__empty { padding: 48px 4px; font-size: 12px; line-height: 1.7; color: var(--color-dim); }
</style>
