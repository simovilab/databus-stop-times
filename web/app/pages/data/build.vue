<script setup lang="ts">
// Build: the two data jobs that turn recordings into something a model can train on.
useHead({ title: 'build – data – stoptimes studio' })
const { data: options, error, refresh } = useDataOptions()
</script>

<template>
  <div class="bd">
    <div class="bd__head">
      <h1 class="sec-h flex-1 !my-0">Build</h1>
    </div>
    <UAlert v-if="error && !options" color="error" variant="subtle" title="Could not read the choices for these forms." :description="error.message" class="mb-3">
      <template #actions><UButton label="Try again" size="xs" variant="outline" @click="() => refresh()" /></template>
    </UAlert>
    <p v-else-if="options && !options.observations.length && !options.static.length" class="bd__hint">
      Builds start from registered datasets, and none are registered yet. <NuxtLink to="/data" class="text-accent hover:underline">Register a recording and a schedule</NuxtLink> first.
    </p>
    <div class="bd__grid">
      <section class="panel" aria-labelledby="bd-a"><div class="panel-header"><h2 id="bd-a" class="micro-label">Arrivals</h2><span class="bd__kind">data.arrivals</span></div><LazyDataBuildArrivalsForm /></section>
      <section class="panel" aria-labelledby="bd-f"><div class="panel-header"><h2 id="bd-f" class="micro-label">Training frame</h2><span class="bd__kind">data.frame</span></div><LazyDataBuildFrameForm /></section>
    </div>
  </div>
</template>

<style scoped>
.bd { padding: 12px; }
.bd__head { display: flex; align-items: center; gap: 8px 12px; margin-bottom: 12px; }
.bd__hint { margin-bottom: 12px; font-size: 11px; color: var(--color-main); border-left: 2px solid var(--color-warn); padding: 2px 10px; }
.bd__grid { display: grid; gap: 12px; grid-template-columns: minmax(0, 1fr); align-items: start; }
@media (min-width: 1024px) { .bd__grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.bd__kind { font-size: 10px; color: var(--color-dim); }
</style>
