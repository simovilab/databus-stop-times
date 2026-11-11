<script setup lang="ts">
// A job's state as LED + word. The word always carries the meaning; the LED repeats it.
import type { JobState } from '~/types/api'

const props = defineProps<{ state: JobState; size?: 'sm' | 'md' }>()

const meta = computed(() => JOB_STATE_META[props.state])
const led = computed(() => {
  switch (meta.value.tone) {
    case 'live': return 'status-led live'
    case 'ok': return 'status-led ok'
    case 'err': return 'status-led err'
    case 'warn': return 'status-led warn'
    default: return props.state === 'queued' ? 'status-led ring' : 'status-led idle'
  }
})
</script>

<template>
  <span class="state" :class="[`tone-${meta.tone}`, size === 'md' ? 'md' : '']">
    <span :class="led" aria-hidden="true" />
    <span class="state__word">{{ meta.label }}</span>
  </span>
</template>

<style scoped>
.state { display: inline-flex; align-items: center; gap: 7px; white-space: nowrap; font-size: 11px; }
.state.md { font-size: 12px; letter-spacing: 0.02em; }
.state__word { color: var(--color-main); }
.tone-err .state__word { color: var(--color-err); }
.tone-live .state__word { color: var(--color-bright); }
.tone-idle .state__word { color: var(--color-dim); }
</style>
