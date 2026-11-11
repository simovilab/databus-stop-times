<script setup lang="ts">
// Train: saved experiments and the training runs, under one sub-navigation.
// This page owns the experiment list and the builder options, so moving between the
// children reuses them.
const route = useRoute()
useExperimentList()
useTrainOptions()

const onRuns = computed(() => route.path === '/train/runs')
</script>

<template>
  <div>
    <nav aria-label="Train" class="train-nav">
      <NuxtLink to="/train" class="subnav-link" :class="{ active: !onRuns }" :aria-current="route.path === '/train' ? 'page' : undefined">
        Experiments
      </NuxtLink>
      <NuxtLink to="/train/runs" class="subnav-link" :class="{ active: onRuns }" :aria-current="onRuns ? 'page' : undefined">
        Runs
      </NuxtLink>
    </nav>
    <NuxtPage />
  </div>
</template>

<style scoped>
.train-nav {
  display: flex;
  align-items: stretch;
  height: 30px;
  padding: 0 12px;
  border-bottom: 1px solid var(--color-hair);
  overflow-x: auto;
  scrollbar-width: none;
}
</style>
