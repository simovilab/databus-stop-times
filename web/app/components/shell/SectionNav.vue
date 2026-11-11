<script setup lang="ts">
// The six top-level sections. Overview matches only `/`; the others own their subtree.
const route = useRoute()

function isActive(to: string): boolean {
  return to === '/' ? route.path === '/' : route.path === to || route.path.startsWith(`${to}/`)
}
</script>

<template>
  <nav aria-label="Sections" class="section-nav">
    <NuxtLink
      v-for="s in SECTIONS"
      :key="s.to"
      :to="s.to"
      class="nav-link"
      :class="{ active: isActive(s.to) }"
      :aria-current="isActive(s.to) ? 'page' : undefined"
      :aria-keyshortcuts="`g ${s.key}`"
    >
      {{ s.label }}
    </NuxtLink>
  </nav>
</template>

<style scoped>
.section-nav {
  display: flex;
  height: 100%;
  overflow-x: auto;
  scrollbar-width: none;
}
.section-nav::-webkit-scrollbar { display: none; }
.section-nav .nav-link { flex: none; }
@media (max-width: 767px) {
  .section-nav .nav-link { flex: 1 0 auto; justify-content: center; padding: 0 8px; letter-spacing: 0.04em; }
  .section-nav .nav-link:last-child { border-right: none; }
}
</style>
