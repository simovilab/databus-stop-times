<script setup lang="ts">
// Rollback: return one pin to the model it served before. Asks for the pin key,
// typed exactly, before it can run.
import type { Pin, RollbackResult } from '~/types/api'
import { ApiError } from '~/composables/useApi'
import { toFormErrors, type FormErrors } from '~/utils/fieldErrors'

const props = defineProps<{ pin: Pin }>()
const emit = defineEmits<{ close: [] }>()
const api = useApi()

const FIELDS = ['source', 'pin', 'confirm'] as const
const FIELD_UI = { label: 'field-label !mb-1', help: 'text-[10px] text-dim', error: 'text-[11px]' }

const confirm = ref('')
const ready = computed(() => confirm.value === props.pin.pin)
const errors = ref<FormErrors>({ fields: {}, general: [] })
const busy = ref(false)
const result = ref<RollbackResult | null>(null)

function err(field: (typeof FIELDS)[number]): string | undefined {
  const m = errors.value.fields[field]
  return m?.length ? m.join('; ') : undefined
}
const fieldless = computed(() => [...errors.value.general, ...(['source', 'pin'] as const).flatMap((f) => errors.value.fields[f] ?? [])])

async function submit() {
  if (!ready.value || busy.value) return
  busy.value = true
  errors.value = { fields: {}, general: [] }
  try {
    result.value = await api.rollbackPin({ source: props.pin.source, pin: props.pin.pin, confirm: confirm.value })
    await refreshNuxtData(['models', 'pins'])
  } catch (e) {
    if (e instanceof ApiError && e.status === 422) errors.value = toFormErrors(e.detail, FIELDS)
    else errors.value = { fields: {}, general: [e instanceof ApiError ? e.message : 'Could not roll the pin back.'] }
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div v-if="result" class="pf" role="status">
    <p class="pf__done">
      <UIcon name="i-lucide-check" class="size-3.5 text-ok" aria-hidden="true" />
      <span>On <b>{{ result.source }}</b>, <code>{{ result.pin }}</code> serves <b>{{ result.restored_artifact_id }}</b> again.</span>
    </p>
    <p v-if="result.warning" class="pf__warn">{{ result.warning }}</p>
    <dl>
      <div class="kv-row"><dt class="k pf__k">profile</dt><dd class="v pf__path" :title="result.profile_path">{{ result.profile_path }}</dd></div>
      <div class="kv-row"><dt class="k pf__k">history</dt><dd class="v pf__path" :title="result.history_path">{{ result.history_path }}</dd></div>
    </dl>
    <div class="pf__actions">
      <UButton label="Close" color="neutral" variant="outline" size="sm" @click="emit('close')" />
    </div>
  </div>

  <form v-else class="pf" novalidate @submit.prevent="submit">
    <p class="pf__what">
      On <b>{{ pin.source }}</b>, <code>{{ pin.pin }}</code> ({{ describePin(pin.pin) }}) goes back from
      <b>{{ pin.artifact_id ?? 'the current model' }}</b> to
      <b>{{ pin.previous_artifact_id ?? 'the model it served before' }}</b>. The current entry is removed from the history.
    </p>

    <UFormField :ui="FIELD_UI" name="confirm" required :error="err('confirm')">
      <template #label>Type <span class="pf__echo">{{ pin.pin }}</span> to confirm</template>
      <UInput v-model="confirm" size="sm" autocomplete="off" spellcheck="false" class="w-full" :aria-label="`Type ${pin.pin} to confirm`" />
    </UFormField>

    <div v-if="fieldless.length" class="pf__general" role="alert">
      <p v-for="(m, i) in fieldless" :key="i">{{ m }}</p>
    </div>

    <div class="pf__actions">
      <UButton label="Close" color="neutral" variant="ghost" size="sm" @click="emit('close')" />
      <UButton type="submit" label="Roll back" icon="i-lucide-undo-2" size="sm" color="warning" :loading="busy" :disabled="!ready" />
    </div>
  </form>
</template>

<style scoped>
.pf { display: flex; flex-direction: column; gap: 14px; }
.pf__what {
  font-size: 12px; line-height: 1.65; color: var(--color-main);
  padding: 8px 10px; border-left: 2px solid var(--color-warn); background: var(--color-raise);
  overflow-wrap: anywhere;
}
.pf__what b, .pf__done b { color: var(--color-bright); font-weight: 600; }
.pf__what code, .pf__done code { color: var(--color-bright); }
.pf__echo { color: var(--color-bright); text-transform: none; letter-spacing: 0.02em; user-select: all; overflow-wrap: anywhere; }
.pf__general { font-size: 11px; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; }
.pf__warn { font-size: 11px; line-height: 1.6; color: var(--color-main); border-left: 2px solid var(--color-warn); padding: 4px 10px; }
.pf__actions { display: flex; justify-content: flex-end; gap: 8px; padding-top: 6px; border-top: 1px solid var(--color-hair); }
.pf__done { font-size: 12px; line-height: 1.65; color: var(--color-main); display: flex; gap: 8px; align-items: baseline; overflow-wrap: anywhere; }
.pf__k { text-transform: none; letter-spacing: 0.02em; flex: none; }
.pf__path { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
</style>
