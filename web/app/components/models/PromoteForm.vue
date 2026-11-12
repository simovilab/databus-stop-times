<script setup lang="ts">
// Promote: point one pin of one source at this model. States the change in one
// sentence and asks for the artifact id, typed exactly, before it can run.
import type { Pin, PromoteResult } from '~/types/api'
import { ApiError } from '~/composables/useApi'
import { toFormErrors, type FormErrors } from '~/utils/fieldErrors'
import type { PinKind } from '~/utils/models'

const props = defineProps<{
  artifactId: string
  sources: readonly string[]
  pins: readonly Pin[]
  defaultSource?: string | null
}>()
const emit = defineEmits<{ close: [] }>()
const api = useApi()

const FIELDS = ['source', 'pin', 'confirm'] as const
const FIELD_UI = { label: 'field-label !mb-1', help: 'text-[10px] text-dim', error: 'text-[11px]' }

const source = ref(
  props.defaultSource && props.sources.includes(props.defaultSource) ? props.defaultSource : (props.sources[0] ?? '')
)
const kind = ref<PinKind>('global')
const routeId = ref('')
const direction = ref<'0' | '1'>('0')
const tripId = ref('')
const confirm = ref('')

const pinKey = computed(() => buildPinKey(kind.value, routeId.value, direction.value, tripId.value))
const current = computed(() => (pinKey.value ? currentArtifact(props.pins, source.value, pinKey.value) : null))
const ready = computed(() => !!source.value.trim() && !!pinKey.value && confirm.value === props.artifactId)

const errors = ref<FormErrors>({ fields: {}, general: [] })
const busy = ref(false)
const result = ref<PromoteResult | null>(null)

function err(field: (typeof FIELDS)[number]): string | undefined {
  const m = errors.value.fields[field]
  return m?.length ? m.join('; ') : undefined
}

async function submit() {
  if (!ready.value || busy.value) return
  busy.value = true
  errors.value = { fields: {}, general: [] }
  try {
    result.value = await api.promoteModel(props.artifactId, { source: source.value.trim(), pin: pinKey.value!, confirm: confirm.value })
    await refreshNuxtData(['models', 'pins', `model:${props.artifactId}`])
  } catch (e) {
    if (e instanceof ApiError && e.status === 422) errors.value = toFormErrors(e.detail, FIELDS)
    else errors.value = { fields: {}, general: [e instanceof ApiError ? e.message : 'Could not promote the model.'] }
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div v-if="result" class="pf" role="status">
    <p class="pf__done">
      <UIcon name="i-lucide-check" class="size-3.5 text-ok" aria-hidden="true" />
      On <b>{{ result.source }}</b>, <code>{{ result.pin }}</code> now serves <b>{{ result.artifact_id }}</b>.
    </p>
    <dl class="pf__res">
      <div class="kv-row"><dt class="k">promotions for this pin</dt><dd class="v">{{ result.promotions_for_pin }}</dd></div>
      <div class="kv-row"><dt class="k">profile</dt><dd class="v pf__path" :title="result.profile_path">{{ result.profile_path }}</dd></div>
      <div class="kv-row"><dt class="k">history</dt><dd class="v pf__path" :title="result.history_path">{{ result.history_path }}</dd></div>
    </dl>
    <div class="pf__actions">
      <NuxtLink to="/models/pins" class="pf__link" @click="emit('close')">See pins</NuxtLink>
      <UButton label="Close" color="neutral" variant="outline" size="sm" @click="emit('close')" />
    </div>
  </div>

  <form v-else class="pf" novalidate @submit.prevent="submit">
    <UFormField :ui="FIELD_UI" label="Source" name="source" required :error="err('source')" help="The agency profile whose pin changes.">
      <USelect v-if="sources.length" v-model="source" size="sm" :items="[...sources]" class="w-full" />
      <UInput v-else v-model="source" size="sm" autocomplete="off" spellcheck="false" placeholder="e.g. bucr" class="w-full" />
    </UFormField>

    <fieldset>
      <legend class="field-label !mb-1">Pin</legend>
      <div class="pf__kinds">
      <label v-for="k in PIN_KINDS" :key="k.value" class="pf__kind" :class="{ on: kind === k.value }">
        <input v-model="kind" type="radio" name="pin-kind" :value="k.value" class="sr-only">
        <span class="pf__kind-name">{{ k.label }}</span>
        <span class="pf__kind-hint">{{ k.hint }}</span>
      </label>
      </div>
    </fieldset>

    <div v-if="kind === 'route' || kind === 'route-dir'" class="pf__row">
      <UFormField :ui="FIELD_UI" label="Route id" name="route" required>
        <UInput v-model="routeId" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
      </UFormField>
      <fieldset v-if="kind === 'route-dir'" class="pf__dir">
        <legend class="field-label">Direction</legend>
        <div class="flex gap-1">
          <label v-for="d in (['0', '1'] as const)" :key="d" class="chip" :class="{ on: direction === d }">
            <input v-model="direction" type="radio" name="pin-dir" :value="d" class="sr-only">{{ d }}
          </label>
        </div>
      </fieldset>
    </div>
    <UFormField v-if="kind === 'trip'" :ui="FIELD_UI" label="Trip id" name="trip" required>
      <UInput v-model="tripId" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
    </UFormField>
    <p v-if="err('pin')" class="pf__err">{{ err('pin') }}</p>

    <p class="pf__what" aria-live="polite">
      <template v-if="!pinKey">Choose a pin and fill in its id.</template>
      <template v-else-if="current === artifactId">
        On <b>{{ source || '…' }}</b>, <code>{{ pinKey }}</code> already serves this model. Promoting again adds a new entry to its history.
      </template>
      <template v-else-if="current">
        On <b>{{ source || '…' }}</b>, <code>{{ pinKey }}</code> ({{ describePin(pinKey) }}) will serve <b>{{ artifactId }}</b> instead of <b>{{ current }}</b>.
      </template>
      <template v-else>
        On <b>{{ source || '…' }}</b>, <code>{{ pinKey }}</code> ({{ describePin(pinKey) }}) will serve <b>{{ artifactId }}</b>. Nothing is pinned there now.
      </template>
    </p>

    <UFormField :ui="FIELD_UI" name="confirm" required :error="err('confirm')">
      <template #label>Type <span class="pf__echo">{{ artifactId }}</span> to confirm</template>
      <UInput v-model="confirm" size="sm" autocomplete="off" spellcheck="false" class="w-full" :aria-label="`Type ${artifactId} to confirm`" />
    </UFormField>

    <div v-if="errors.general.length" class="pf__general" role="alert">
      <p v-for="(m, i) in errors.general" :key="i">{{ m }}</p>
    </div>

    <div class="pf__actions">
      <UButton label="Close" color="neutral" variant="ghost" size="sm" @click="emit('close')" />
      <UButton type="submit" label="Promote" icon="i-lucide-arrow-up-right" size="sm" :loading="busy" :disabled="!ready" />
    </div>
  </form>
</template>

<style scoped>
.pf { display: flex; flex-direction: column; gap: 14px; }
.pf__kinds { display: grid; gap: 1px; background: var(--color-line); border: 1px solid var(--color-line); }
.pf__kind { display: grid; grid-template-columns: 1fr auto; gap: 0 10px; padding: 6px 10px; background: var(--color-panel); cursor: pointer; font-size: 12px; }
.pf__kind.on { background: var(--color-accent-wash); box-shadow: inset 2px 0 0 var(--color-accent); }
.pf__kind:has(input:focus-visible) { outline: 1px solid var(--color-accent); outline-offset: -1px; }
.pf__kind-name { color: var(--color-bright); }
.pf__kind-hint { font-size: 10px; color: var(--color-dim); align-self: center; }
.pf__kind.on .pf__kind-hint { color: var(--color-main); }
.pf__row { display: grid; grid-template-columns: 1fr auto; gap: 12px; align-items: start; }
.pf__dir .chip:has(input:focus-visible) { outline: 1px solid var(--color-accent); outline-offset: 1px; }
.pf__what {
  font-size: 12px; line-height: 1.65; color: var(--color-main);
  padding: 8px 10px; border-left: 2px solid var(--color-accent); background: var(--color-raise);
  overflow-wrap: anywhere;
}
.pf__what b, .pf__done b { color: var(--color-bright); font-weight: 600; }
.pf__what code, .pf__done code { color: var(--color-bright); }
.pf__echo { color: var(--color-bright); text-transform: none; letter-spacing: 0.02em; user-select: all; overflow-wrap: anywhere; }
.pf__err { font-size: 11px; color: var(--color-err); margin-top: -8px; }
.pf__general { font-size: 11px; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; }
.pf__actions { display: flex; justify-content: flex-end; align-items: center; gap: 8px; padding-top: 6px; border-top: 1px solid var(--color-hair); }
.pf__done { font-size: 12px; line-height: 1.65; color: var(--color-main); display: flex; gap: 8px; align-items: baseline; overflow-wrap: anywhere; }
.pf__res .k { text-transform: none; letter-spacing: 0.02em; flex: none; }
.pf__path { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pf__link { margin-right: auto; font-size: 11px; color: var(--color-accent); }
.pf__link:hover { text-decoration: underline; text-underline-offset: 3px; }
</style>
