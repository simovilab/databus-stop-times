<script setup lang="ts">
// Remove a dataset from the catalog. Asks for its name, typed exactly. Files are never deleted.
import type { DatasetSummary } from '~/types/api'
import { ApiError } from '~/composables/useApi'

const props = defineProps<{ name: string; dataset: DatasetSummary | null }>()
const emit = defineEmits<{ removed: []; close: [] }>()
const api = useApi()

const confirm = ref('')
const ready = computed(() => confirm.value === props.name)
const busy = ref(false)
const problem = ref<string | null>(null)

async function submit() {
  if (!ready.value || busy.value) return
  busy.value = true
  problem.value = null
  try {
    await api.removeDataset(props.name)
    await refreshDatasets()
    emit('removed')
  } catch (e) {
    problem.value = e instanceof ApiError ? e.message : 'Could not remove the dataset.'
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <form class="rm" novalidate @submit.prevent="submit">
    <p class="rm__what">
      Removes <b>{{ name }}</b> from the data catalog, so its name stops resolving.
      <b>The files are not deleted</b><template v-if="dataset">: <code>{{ dataset.location }}</code> stays where it is</template>.
      Experiments and replays that name it will no longer find it until it is registered again.
    </p>
    <UFormField :ui="{ label: 'field-label !mb-1' }">
      <template #label>Type <span class="rm__echo">{{ name }}</span> to confirm</template>
      <UInput v-model="confirm" size="sm" autocomplete="off" spellcheck="false" class="w-full" :aria-label="`Type ${name} to confirm`" />
    </UFormField>
    <p v-if="problem" class="rm__bad" role="alert">{{ problem }}</p>
    <div class="rm__actions">
      <UButton label="Close" color="neutral" variant="ghost" size="sm" @click="emit('close')" />
      <UButton type="submit" label="Remove" icon="i-lucide-trash-2" size="sm" color="error" :loading="busy" :disabled="!ready" />
    </div>
  </form>
</template>

<style scoped>
.rm { display: flex; flex-direction: column; gap: 14px; }
.rm__what { font-size: 12px; line-height: 1.65; color: var(--color-main); padding: 8px 10px; border-left: 2px solid var(--color-err); background: var(--color-raise); overflow-wrap: anywhere; }
.rm__what b { color: var(--color-bright); font-weight: 600; }
.rm__what code { color: var(--color-bright); }
.rm__echo { color: var(--color-bright); text-transform: none; letter-spacing: 0.02em; user-select: all; overflow-wrap: anywhere; }
.rm__bad { font-size: 11px; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; }
.rm__actions { display: flex; justify-content: flex-end; gap: 8px; padding-top: 6px; border-top: 1px solid var(--color-hair); }
</style>
