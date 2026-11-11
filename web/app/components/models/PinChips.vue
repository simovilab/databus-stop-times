<script setup lang="ts">
// Where a model is pinned, as quiet chips: "source · pin".
import type { PinRef } from '~/types/api'

withDefaults(defineProps<{ pins: readonly PinRef[]; showSource?: boolean }>(), { showSource: true })
</script>

<template>
  <span v-if="pins.length" class="pc">
    <span v-for="p in pins" :key="`${p.source}|${p.pin}`" class="pc__chip" :title="`Pinned for ${describePin(p.pin)} on ${p.source}`">
      <UIcon name="i-lucide-pin" class="size-2.5 text-accent" aria-hidden="true" />
      <template v-if="showSource"><span class="text-dim">{{ p.source }}</span><span class="text-dim" aria-hidden="true">·</span></template>
      <span>{{ p.pin }}</span>
    </span>
  </span>
  <span v-else class="text-dim">—</span>
</template>

<style scoped>
.pc { display: inline-flex; flex-wrap: wrap; gap: 4px; }
.pc__chip {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 1px 6px; font-size: 10.5px; color: var(--color-main);
  border: 1px solid color-mix(in oklab, var(--color-accent) 35%, var(--color-line));
  background: var(--color-accent-dim);
  white-space: nowrap;
}
</style>
