<script setup lang="ts">
// Delete a saved experiment. Asks for its name, typed exactly. Models already trained from it stay.
import { ApiError } from '~/composables/useApi'

const props = defineProps<{ name: string }>()
const emit = defineEmits<{ deleted: []; close: [] }>()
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
    await api.deleteExperiment(props.name)
    await refreshNuxtData('experiments')
    emit('deleted')
  } catch (e) {
    problem.value = e instanceof ApiError ? e.message : 'Could not delete the experiment.'
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <form class="df" novalidate @submit.prevent="submit">
    <p class="df__what">
      Deletes the saved file for <b>{{ name }}</b>. Models already trained from it stay in the registry, and past runs keep their copy.
    </p>
    <UFormField :ui="{ label: 'field-label !mb-1' }">
      <template #label>Type <span class="df__echo">{{ name }}</span> to confirm</template>
      <UInput v-model="confirm" size="sm" autocomplete="off" spellcheck="false" class="w-full" :aria-label="`Type ${name} to confirm`" />
    </UFormField>
    <p v-if="problem" class="df__bad" role="alert">{{ problem }}</p>
    <div class="df__actions">
      <UButton label="Close" color="neutral" variant="ghost" size="sm" @click="emit('close')" />
      <UButton type="submit" label="Delete" icon="i-lucide-trash-2" size="sm" color="error" :loading="busy" :disabled="!ready" />
    </div>
  </form>
</template>

<style scoped>
.df { display: flex; flex-direction: column; gap: 14px; }
.df__what { font-size: 12px; line-height: 1.65; color: var(--color-main); padding: 8px 10px; border-left: 2px solid var(--color-err); background: var(--color-raise); overflow-wrap: anywhere; }
.df__what b { color: var(--color-bright); font-weight: 600; }
.df__echo { color: var(--color-bright); text-transform: none; letter-spacing: 0.02em; user-select: all; overflow-wrap: anywhere; }
.df__bad { font-size: 11px; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; }
.df__actions { display: flex; justify-content: flex-end; gap: 8px; padding-top: 6px; border-top: 1px solid var(--color-hair); }
</style>
