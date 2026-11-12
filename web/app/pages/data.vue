<script setup lang="ts">
// Data: datasets, builds and the recorder, under one sub-navigation.
// This page owns the dataset list and the form choices, so moving between the children reuses them.
const route = useRoute()
useDatasetList()
useDataOptions()

const TABS = [
  { to: '/data', label: 'Sources' },
  { to: '/data/build', label: 'Build' },
  { to: '/data/agencies', label: 'Agencies' },
  { to: '/data/recorder', label: 'Recorder' }
] as const

// Sources also covers the dataset pages (coverage and diagnosis live under /data/<name>).
const active = computed(() => TABS.find((t) => t.to !== '/data' && route.path === t.to)?.to ?? '/data')
</script>

<template>
  <div>
    <nav aria-label="Data" class="data-nav">
      <NuxtLink v-for="t in TABS" :key="t.to" :to="t.to" class="subnav-link" :class="{ active: active === t.to }" :aria-current="route.path === t.to ? 'page' : undefined">
        {{ t.label }}
      </NuxtLink>
    </nav>
    <NuxtPage />
  </div>
</template>

<style scoped>
.data-nav {
  display: flex;
  align-items: stretch;
  height: 30px;
  padding: 0 12px;
  border-bottom: 1px solid var(--color-hair);
  overflow-x: auto;
  scrollbar-width: none;
}
</style>
