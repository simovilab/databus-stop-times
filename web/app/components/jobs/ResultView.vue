<script setup lang="ts">
// A job's result: plain numbers and words as rows, nested parts folded away
// (open one to read its JSON). Empty parts ({} / []) are listed as "none".
const props = defineProps<{ result: Record<string, unknown> }>()

function isEmpty(v: unknown): boolean {
  return v == null || (Array.isArray(v) ? v.length === 0 : typeof v === 'object' && Object.keys(v as object).length === 0)
}
function fmt(v: unknown): string {
  if (typeof v === 'number') return Number.isInteger(v) ? v.toLocaleString() : v.toPrecision(4)
  if (v == null) return '—'
  return String(v)
}
function label(k: string): string {
  return k.replace(/_/g, ' ')
}

const scalars = computed(() =>
  Object.entries(props.result).filter(([, v]) => v === null || typeof v !== 'object' || isEmpty(v))
)
const nested = computed(() =>
  Object.entries(props.result).filter(([, v]) => v !== null && typeof v === 'object' && !isEmpty(v))
)
</script>

<template>
  <div>
    <div v-for="[k, v] in scalars" :key="k" class="kv-row">
      <span class="k">{{ label(k) }}</span>
      <span class="v">{{ isEmpty(v) && typeof v === 'object' ? 'none' : fmt(v) }}</span>
    </div>
    <details v-for="[k, v] in nested" :key="k" class="rv">
      <summary class="rv__sum">
        <UIcon name="i-lucide-chevron-right" class="rv__chev size-3" aria-hidden="true" />
        {{ label(k) }}
        <span class="rv__n">{{ Array.isArray(v) ? `${v.length} items` : `${Object.keys(v as object).length} keys` }}</span>
      </summary>
      <pre class="rv__json">{{ JSON.stringify(v, null, 2) }}</pre>
    </details>
  </div>
</template>

<style scoped>
.rv { border-bottom: 1px solid var(--color-hair); }
.rv:last-child { border-bottom: none; }
.rv__sum {
  display: flex; align-items: center; gap: 6px; padding: 5px 0; cursor: pointer; list-style: none;
  font-size: 10px; letter-spacing: 0.06em; text-transform: uppercase; color: var(--color-dim);
}
.rv__sum::-webkit-details-marker { display: none; }
.rv__sum:hover { color: var(--color-main); }
.rv__chev { transition: transform 0.15s; }
.rv[open] .rv__chev { transform: rotate(90deg); }
.rv__n { margin-left: auto; text-transform: none; letter-spacing: 0; }
.rv__json { margin: 0 0 8px; padding: 8px; max-height: 280px; overflow: auto; font-size: 10.5px; line-height: 1.55; background: var(--color-void); border: 1px solid var(--color-hair); color: var(--color-main); }
</style>
