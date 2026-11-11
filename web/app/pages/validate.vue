<script setup lang="ts">
// Validate: the existing validation screens, unchanged, under a quiet sub-navigation.
const route = useRoute()

const LINKS = [
  { to: '/validate', label: 'Console', exact: true },
  { to: '/validate/runs', label: 'Leaderboard', exact: false },
  { to: '/validate/explorer', label: 'Explorer', exact: true },
  { to: '/validate/telemetry', label: 'Telemetry', exact: true }
] as const

function active(l: (typeof LINKS)[number]): boolean {
  return l.exact ? route.path === l.to : route.path.startsWith(l.to)
}
</script>

<template>
  <div class="validate" style="--shell-h: 71px">
    <nav aria-label="Validate" class="validate-nav">
      <NuxtLink
        v-for="l in LINKS"
        :key="l.to"
        :to="l.to"
        class="subnav-link"
        :class="{ active: active(l) }"
        :aria-current="active(l) ? 'page' : undefined"
      >
        {{ l.label }}
      </NuxtLink>
    </nav>
    <NuxtPage />
  </div>
</template>

<style scoped>
.validate-nav {
  display: flex;
  align-items: stretch;
  height: 30px;
  padding: 0 12px;
  border-bottom: 1px solid var(--color-hair);
  overflow-x: auto;
  scrollbar-width: none;
}
</style>
