<script setup lang="ts">
import type { RunInfo } from '~/types/api'

useHead({ title: 'explorer – stoptimes val' })

const api = useApi()

const { data: allRuns, error: runsError } = useAsyncData<RunInfo[]>('runs', () => api.getRuns(), {
  default: () => []
})
const loadError = computed(() =>
  runsError.value ? 'Could not load runs. Is the backend running?' : null
)
const runs = computed(() =>
  allRuns.value
    .filter((r) => r.status === 'done')
    .sort((a, b) => (toDate(b.started_at)?.getTime() ?? 0) - (toDate(a.started_at)?.getTime() ?? 0))
)
const selectedRunId = ref<string>('')
watch(
  runs,
  (list) => {
    if (!selectedRunId.value && list.length > 0) selectedRunId.value = list[0]!.id
  },
  { immediate: true }
)

const runItems = computed(() => runs.value.map((r) => ({ label: r.id, value: r.id })))
</script>

<template>
  <div class="p-3 space-y-3">
    <div class="flex items-center gap-3">
      <h1 class="sec-h flex-1 !my-0">Explorer</h1>
      <USelect
        v-model="selectedRunId"
        :items="runItems"
        :disabled="runs.length === 0"
        placeholder="select a completed run…"
        aria-label="Run to explore"
        class="w-72"
      />
    </div>

    <UAlert v-if="loadError" color="error" variant="subtle" :title="loadError" />

    <div v-if="!loadError && runs.length === 0" class="text-center py-16 text-dim text-sm">
      No completed runs yet. Finish a run to explore its results here.
    </div>

    <LazyExplorerBody v-else-if="selectedRunId" :key="selectedRunId" :run-id="selectedRunId" />
  </div>
</template>
