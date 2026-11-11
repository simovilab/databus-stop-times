<script setup lang="ts">
import type { Job, JobState } from '~/types/api'

useHead({ title: 'jobs – stoptimes studio' })

const api = useApi()
const route = useRoute()
const router = useRouter()
const now = useNow(1000)

const filter = computed<JobState | null>(() => {
  const s = route.query.state
  return typeof s === 'string' && (JOB_STATES as string[]).includes(s) ? (s as JobState) : null
})

const { data: jobs, error, status, refresh } = useAsyncData<Job[]>(
  () => `jobs:${filter.value ?? 'all'}`,
  () => api.listJobs({ state: filter.value ?? undefined, limit: 200 }),
  { default: () => [] }
)
useVisibleInterval(() => refresh(), 2000, { immediate: false })

const { isViewer } = useSession()
const formOpen = ref(route.query.new === '1' && !isViewer.value)

function setFilter(s: JobState | null) {
  router.replace({ query: { ...route.query, state: s ?? undefined } })
}
</script>

<template>
  <div class="p-3">
    <div class="flex flex-wrap items-center gap-3 mb-3">
      <h1 class="sec-h flex-1 !my-0">Jobs</h1>
      <ShellReadOnly v-if="isViewer" what="Starting a job" />
      <UButton v-else label="New job" icon="i-lucide-plus" size="xs" @click="formOpen = true" />
    </div>

    <div class="flex flex-wrap gap-1 mb-3" role="group" aria-label="Filter by state">
      <button type="button" class="chip" :class="{ on: !filter }" :aria-pressed="!filter" @click="setFilter(null)">all</button>
      <button
        v-for="s in JOB_STATES"
        :key="s"
        type="button"
        class="chip"
        :class="{ on: filter === s }"
        :aria-pressed="filter === s"
        @click="setFilter(filter === s ? null : s)"
      >
        {{ JOB_STATE_META[s].label }}
      </button>
    </div>

    <UAlert
      v-if="error"
      color="error"
      variant="subtle"
      title="Could not load jobs. Is the Studio API running?"
      :description="error.message"
      class="mb-3"
    />

    <div v-if="jobs.length" class="panel">
      <JobsTable :jobs="jobs" :now="now" />
    </div>

    <div v-else-if="status !== 'pending' && !error && filter" class="empty">
      <p>No {{ JOB_STATE_META[filter].label }} jobs.</p>
      <button type="button" class="text-accent hover:underline mt-2" @click="setFilter(null)">Show all jobs</button>
    </div>

    <div v-else-if="status !== 'pending' && !error" class="empty">
      <p class="text-bright">No jobs yet.</p>
      <p class="mt-2 max-w-[60ch]">
        A job is one command that Studio runs for you on the server: a validation replay now, and later
        training runs and dataset builds. Its settings are saved, its log is kept, and its page shows the
        exact command, so you can run the same thing by hand.
      </p>
      <UButton v-if="!isViewer" label="New job" icon="i-lucide-plus" size="xs" class="mt-4" @click="formOpen = true" />
    </div>

    <USlideover v-if="!isViewer" v-model:open="formOpen" title="New job" description="Runs on the Studio server; you can follow it here.">
      <template #body>
        <LazyJobsNewJobForm v-if="formOpen" @created="(j) => router.push(`/jobs/${j.id}`)" @close="formOpen = false" />
      </template>
    </USlideover>
  </div>
</template>

<style scoped>
.empty { padding: 48px 4px; font-size: 12px; line-height: 1.7; color: var(--color-dim); }
</style>
