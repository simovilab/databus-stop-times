<script setup lang="ts">
// Header indicator: how many jobs are running or waiting. Links to /jobs.
const { jobs } = useActiveJobs()

const running = computed(() => jobs.value.filter((j) => j.state === 'running').length)
const queued = computed(() => jobs.value.filter((j) => j.state === 'queued').length)

const text = computed(() => {
  if (running.value === 0 && queued.value === 0) return 'no jobs running'
  const parts = []
  if (running.value) parts.push(`${running.value} running`)
  if (queued.value) parts.push(`${queued.value} queued`)
  return parts.join(', ')
})
</script>

<template>
  <NuxtLink to="/jobs" class="jobs-ind" :class="{ busy: running || queued }" :title="`Jobs: ${text}`">
    <span :class="running ? 'status-led live' : queued ? 'status-led ring' : 'status-led idle'" aria-hidden="true" />
    <span class="jobs-ind__text">{{ text }}</span>
  </NuxtLink>
</template>

<style scoped>
.jobs-ind {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  height: 24px;
  padding: 0 8px;
  border: 1px solid transparent;
  color: var(--color-dim);
  font-size: 11px;
  white-space: nowrap;
  transition: border-color 0.15s, color 0.15s;
}
.jobs-ind:hover { border-color: var(--color-line); color: var(--color-main); }
.jobs-ind.busy { color: var(--color-main); }
@media (max-width: 520px) {
  .jobs-ind:not(.busy) .jobs-ind__text { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
}
</style>
