<script setup lang="ts">
// One model parameter. Scalars are editable; anything else is shown and left alone.
import type { ParamOption } from '~/types/api'

const props = defineProps<{ name: string; value: unknown; option?: ParamOption; readonly: boolean }>()
const emit = defineEmits<{ update: [value: unknown]; drop: [] }>()

const scalar = computed(() => isScalar(props.value))
const hint = computed(() => props.option?.type_hint ?? '')
const asText = computed(() => (props.value === null || props.value === undefined ? '' : String(props.value)))
</script>

<template>
  <li class="pr">
    <label :for="`p-${name}`" class="pr__name" :title="option?.description || undefined">
      {{ name }}<span v-if="hint" class="pr__hint">{{ hint }}</span>
    </label>
    <div class="pr__val">
      <template v-if="scalar">
        <USwitch v-if="typeof value === 'boolean'" :id="`p-${name}`" :model-value="value" size="sm" :disabled="readonly"
          :aria-label="name" @update:model-value="(v) => emit('update', v)" />
        <UInput v-else :id="`p-${name}`" :model-value="asText" size="xs" class="w-full" autocomplete="off" spellcheck="false"
          :disabled="readonly" @update:model-value="(v) => emit('update', coerceParam(String(v), value, hint))" />
      </template>
      <span v-else :id="`p-${name}`" class="pr__fixed" :title="'Kept as saved; edit it in the YAML file.'">{{ paramSummary(value) }}</span>
      <button v-if="!readonly" type="button" class="pr__x" :aria-label="`Remove ${name}`" @click="emit('drop')">
        <UIcon name="i-lucide-x" class="size-3" aria-hidden="true" />
      </button>
    </div>
  </li>
</template>

<style scoped>
.pr { display: grid; grid-template-columns: minmax(0, 11rem) minmax(0, 1fr); gap: 4px 12px; align-items: center; font-size: 11px; }
@media (max-width: 520px) { .pr { grid-template-columns: minmax(0, 1fr); } }
.pr__name { color: var(--color-main); overflow-wrap: anywhere; }
.pr__hint { margin-left: 6px; font-size: 10px; color: var(--color-dim); }
.pr__val { display: flex; align-items: center; gap: 6px; min-width: 0; }
.pr__fixed { flex: 1; min-width: 0; padding: 3px 8px; border: 1px dashed var(--color-line); color: var(--color-dim); overflow-wrap: anywhere; }
.pr__x { display: inline-flex; padding: 2px; color: var(--color-dim); }
.pr__x:hover { color: var(--color-err); }
</style>
