<script setup lang="ts">
import type { JobProgress } from '~/types/api'

const props = defineProps<{ progress: JobProgress }>()
const pct = computed(() => {
  const { done, total } = props.progress
  return done != null && total ? Math.min(100, Math.max(0, (done / total) * 100)) : null
})
</script>

<template>
  <div class="prog">
    <div class="prog__row">
      <span class="prog__stage">{{ progress.stage }}</span>
      <span v-if="progress.done != null" class="prog__n">
        {{ progress.done.toLocaleString() }}<template v-if="progress.total"> / {{ progress.total.toLocaleString() }}</template>
        <template v-if="pct !== null"> · {{ pct.toFixed(0) }}%</template>
      </span>
    </div>
    <div
      class="mbar"
      role="progressbar"
      :aria-valuenow="pct ?? undefined"
      aria-valuemin="0"
      aria-valuemax="100"
      :aria-label="progress.stage"
    >
      <span :style="{ width: pct === null ? '100%' : `${pct}%`, background: pct === null ? 'var(--color-ref)' : 'var(--color-accent)' }" />
    </div>
  </div>
</template>

<style scoped>
.prog__row { display: flex; justify-content: space-between; gap: 8px; font-size: 11px; margin-bottom: 5px; }
.prog__stage { color: var(--color-bright); }
.prog__n { color: var(--color-dim); font-variant-numeric: tabular-nums; }
.mbar > span { transition: width 0.4s cubic-bezier(0.2, 0, 0, 1); }
</style>
