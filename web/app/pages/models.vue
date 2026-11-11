<script setup lang="ts">
// Models: the registry (list and cards) and the pins, under one sub-navigation.
// This page owns the `models` and `pins` data so moving between the children
// reuses it instead of fetching again.
const route = useRoute()
useModelList()
usePinList()

const onPins = computed(() => route.path === '/models/pins')
</script>

<template>
  <div>
    <nav aria-label="Models" class="models-nav">
      <NuxtLink to="/models" class="subnav-link" :class="{ active: !onPins }" :aria-current="route.path === '/models' ? 'page' : undefined">
        Registry
      </NuxtLink>
      <NuxtLink to="/models/pins" class="subnav-link" :class="{ active: onPins }" :aria-current="onPins ? 'page' : undefined">
        Pins
      </NuxtLink>
    </nav>
    <NuxtPage />
  </div>
</template>

<style scoped>
.models-nav {
  display: flex;
  align-items: stretch;
  height: 30px;
  padding: 0 12px;
  border-bottom: 1px solid var(--color-hair);
  overflow-x: auto;
  scrollbar-width: none;
}
</style>
