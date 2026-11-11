<script setup lang="ts">
// A job's config as key/value rows, in the order the server sent them.
const props = defineProps<{ config: Record<string, unknown> }>()

function show(v: unknown): string {
  if (v === null || v === undefined) return '—'
  if (Array.isArray(v)) return v.length ? v.join(', ') : '—'
  if (typeof v === 'object') return JSON.stringify(v)
  return String(v)
}
const rows = computed(() => Object.entries(props.config).map(([k, v]) => ({ k, v: show(v) })))
</script>

<template>
  <div v-if="rows.length">
    <div v-for="r in rows" :key="r.k" class="kv-row">
      <span class="k">{{ r.k }}</span>
      <span class="v text-right break-all">{{ r.v }}</span>
    </div>
  </div>
  <p v-else class="text-[11px] text-dim">No settings; the job runs with its defaults.</p>
</template>
