<script setup lang="ts">
// An honest placeholder for a section that a later phase builds:
// what it will hold, which phase brings it, and what to use meanwhile.
defineProps<{
  title: string
  phase: number
  summary: string
  parts: ReadonlyArray<{ name: string; does: string }>
}>()
</script>

<template>
  <div class="ph">
    <header class="ph-head">
      <h1 class="ph-title">{{ title }}</h1>
      <span class="ph-phase"><UIcon name="i-lucide-hammer" class="size-3" aria-hidden="true" /> Arrives in phase {{ phase }}</span>
    </header>
    <p class="ph-summary">{{ summary }}</p>

    <h2 class="sec-h">What this section will hold</h2>
    <dl class="ph-parts">
      <template v-for="p in parts" :key="p.name">
        <dt>{{ p.name }}</dt>
        <dd>{{ p.does }}</dd>
      </template>
    </dl>

    <template v-if="$slots.meanwhile">
      <h2 class="sec-h">Until then</h2>
      <p class="ph-meanwhile"><slot name="meanwhile" /></p>
    </template>
  </div>
</template>

<style scoped>
.ph { max-width: 760px; padding: 28px 16px 48px; margin: 0 auto 0 0; }
@media (min-width: 768px) { .ph { padding: 40px 32px 64px; } }
.ph-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 8px 16px; }
.ph-title { font-size: 20px; color: var(--color-bright); font-weight: 600; letter-spacing: 0.01em; }
.ph-phase {
  display: inline-flex; align-items: center; gap: 6px;
  font-size: 11px; color: var(--color-dim);
  padding: 2px 8px; border: 1px solid var(--color-line);
}
.ph-summary { margin-top: 10px; font-size: 12px; line-height: 1.7; color: var(--color-main); max-width: 68ch; }
.ph-parts {
  display: grid;
  grid-template-columns: minmax(110px, auto) 1fr;
  border-top: 1px solid var(--color-line);
}
.ph-parts dt, .ph-parts dd { padding: 9px 0; border-bottom: 1px solid var(--color-hair); font-size: 12px; }
.ph-parts dt { color: var(--color-bright); padding-right: 20px; }
.ph-parts dd { color: var(--color-main); line-height: 1.6; }
@media (max-width: 520px) {
  .ph-parts { grid-template-columns: 1fr; }
  .ph-parts dt { border-bottom: none; padding-bottom: 0; }
}
.ph-meanwhile { font-size: 12px; line-height: 1.7; color: var(--color-main); max-width: 68ch; }
.ph-meanwhile :deep(code) { color: var(--color-bright); background: var(--color-raise); padding: 1px 5px; border: 1px solid var(--color-hair); }
</style>
