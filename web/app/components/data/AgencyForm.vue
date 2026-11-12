<script setup lang="ts">
// Create or edit an agency file (`<sources>/<name>.yaml`). Field errors come from the server (422).
// Keys this form does not show (headers, auth, serving pins) are kept as they are when editing.
import { ApiError } from '~/composables/useApi'
import { toFormErrors, type FormErrors } from '~/utils/fieldErrors'
import type { SourceDoc } from '~/types/api'

const props = defineProps<{ doc: SourceDoc | null }>()
const emit = defineEmits<{ saved: [name: string]; close: [] }>()
const api = useApi()

const FIELDS = [
  'name', 'timezone', 'holiday_region', 'gtfs_static_url', 'vehicle_positions_url', 'vehicle_positions_format',
  'trip_updates_url', 'trip_updates_format', 'poll_interval_s', 'arrival_radius_m', 'dwell_s', 'shape_threshold_m'
] as const
const FIELD_UI = { label: 'field-label !mb-1', help: 'text-[10px] text-dim', error: 'text-[11px]' }
const NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/
const FORMATS = [
  { label: 'Detect (auto)', value: 'auto' },
  { label: 'JSON', value: 'json' },
  { label: 'Protobuf', value: 'pb' }
]

const editing = computed(() => !!props.doc)
const c = props.doc?.config ?? {}
const text = (k: string, fallback = '') => (c[k] == null ? fallback : String(c[k]))
const draft = ref({
  name: props.doc?.name ?? '',
  timezone: text('timezone'),
  holiday_region: text('holiday_region'),
  gtfs_static_url: text('gtfs_static_url'),
  vehicle_positions_url: text('vehicle_positions_url'),
  vehicle_positions_format: text('vehicle_positions_format', 'auto'),
  trip_updates_url: text('trip_updates_url'),
  trip_updates_format: text('trip_updates_format', 'auto'),
  poll_interval_s: text('poll_interval_s', '10'),
  arrival_radius_m: text('arrival_radius_m'),
  dwell_s: text('dwell_s'),
  shape_threshold_m: text('shape_threshold_m')
})

const errors = ref<FormErrors>({ fields: {}, general: [] })
const busy = ref(false)

const nameProblem = computed(() => {
  const n = draft.value.name.trim()
  return n && !NAME_PATTERN.test(n) ? 'Use letters, digits and . _ - only, starting with a letter or digit.' : null
})

function err(field: (typeof FIELDS)[number]): string | undefined {
  const m = errors.value.fields[field]
  return m?.length ? m.join('; ') : undefined
}

const NUMBERS = ['poll_interval_s', 'arrival_radius_m', 'dwell_s', 'shape_threshold_m'] as const
const TEXTS = ['timezone', 'holiday_region', 'gtfs_static_url', 'vehicle_positions_url', 'trip_updates_url'] as const

function body(): Record<string, unknown> {
  // Start from the file, so keys without a field survive; empty fields are left out and the server says what is required.
  const b: Record<string, unknown> = { ...(props.doc?.config ?? {}) }
  const d = draft.value
  const put = (k: string, v: unknown) => { if (v === '' || v == null) delete b[k]; else b[k] = v }
  put('name', d.name.trim())
  for (const k of TEXTS) put(k, d[k].trim())
  for (const k of NUMBERS) {
    const raw = d[k].trim()
    put(k, raw === '' ? '' : Number.isFinite(Number(raw)) ? Number(raw) : raw)
  }
  put('vehicle_positions_format', d.vehicle_positions_format === 'auto' && !('vehicle_positions_format' in b) ? '' : d.vehicle_positions_format)
  put('trip_updates_format', d.trip_updates_format === 'auto' && !('trip_updates_format' in b) ? '' : d.trip_updates_format)
  return b
}

async function submit() {
  if (busy.value || nameProblem.value) return
  busy.value = true
  errors.value = { fields: {}, general: [] }
  try {
    const saved = props.doc ? await api.saveSource(props.doc.name, body()) : await api.createSource(body())
    await refreshAgencies()
    emit('saved', saved.name)
  } catch (e) {
    if (e instanceof ApiError && e.status === 422) errors.value = toFormErrors(e.detail, FIELDS)
    else errors.value = { fields: {}, general: [e instanceof ApiError ? e.message : 'Could not save the agency.'] }
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <form class="ag" novalidate @submit.prevent="submit">
    <UFormField :ui="FIELD_UI" label="Name" name="name" required :error="nameProblem ?? err('name')" :help="editing ? 'The file name; it cannot change.' : 'Saved as <name>.yaml. Datasets and models refer to the agency by it.'">
      <UInput v-model="draft.name" size="sm" autocomplete="off" spellcheck="false" class="w-full" :disabled="editing" />
    </UFormField>

    <div class="ag__row">
      <UFormField :ui="FIELD_UI" label="Time zone" name="timezone" :error="err('timezone')" help="IANA name, e.g. America/New_York.">
        <UInput v-model="draft.timezone" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
      </UFormField>
      <UFormField :ui="FIELD_UI" label="Holiday region" name="holiday_region" :error="err('holiday_region')" help="Optional, e.g. US-MA.">
        <UInput v-model="draft.holiday_region" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
      </UFormField>
    </div>

    <fieldset class="ag__set">
      <legend class="ag__legend">Feeds</legend>

      <UFormField :ui="FIELD_UI" label="Static GTFS URL" name="gtfs_static_url" required :error="err('gtfs_static_url')" help="The schedule zip.">
        <DataFeedCheck :url="draft.gtfs_static_url" kind="static" label="static GTFS">
          <UInput v-model="draft.gtfs_static_url" size="sm" type="url" autocomplete="off" spellcheck="false" class="w-full" />
        </DataFeedCheck>
      </UFormField>

      <UFormField :ui="FIELD_UI" label="Vehicle positions URL" name="vehicle_positions_url" required :error="err('vehicle_positions_url')">
        <DataFeedCheck :url="draft.vehicle_positions_url" kind="realtime" label="vehicle positions">
          <UInput v-model="draft.vehicle_positions_url" size="sm" type="url" autocomplete="off" spellcheck="false" class="w-full" />
        </DataFeedCheck>
      </UFormField>
      <UFormField :ui="FIELD_UI" label="Vehicle positions format" name="vehicle_positions_format" :error="err('vehicle_positions_format')">
        <USelect v-model="draft.vehicle_positions_format" size="sm" :items="FORMATS" class="w-full" />
      </UFormField>

      <UFormField :ui="FIELD_UI" label="Trip updates URL" name="trip_updates_url" required :error="err('trip_updates_url')">
        <DataFeedCheck :url="draft.trip_updates_url" kind="realtime" label="trip updates">
          <UInput v-model="draft.trip_updates_url" size="sm" type="url" autocomplete="off" spellcheck="false" class="w-full" />
        </DataFeedCheck>
      </UFormField>
      <UFormField :ui="FIELD_UI" label="Trip updates format" name="trip_updates_format" :error="err('trip_updates_format')">
        <USelect v-model="draft.trip_updates_format" size="sm" :items="FORMATS" class="w-full" />
      </UFormField>
    </fieldset>

    <fieldset class="ag__set">
      <legend class="ag__legend">Polling and arrival detection</legend>
      <div class="ag__row">
        <UFormField :ui="FIELD_UI" label="Poll interval (s)" name="poll_interval_s" required :error="err('poll_interval_s')">
          <UInput v-model="draft.poll_interval_s" size="sm" inputmode="numeric" class="w-full" />
        </UFormField>
        <UFormField :ui="FIELD_UI" label="Arrival radius (m)" name="arrival_radius_m" :error="err('arrival_radius_m')" help="Default 40.">
          <UInput v-model="draft.arrival_radius_m" size="sm" inputmode="decimal" class="w-full" />
        </UFormField>
        <UFormField :ui="FIELD_UI" label="Dwell (s)" name="dwell_s" :error="err('dwell_s')" help="Default 0.">
          <UInput v-model="draft.dwell_s" size="sm" inputmode="decimal" class="w-full" />
        </UFormField>
        <UFormField :ui="FIELD_UI" label="Shape threshold (m)" name="shape_threshold_m" :error="err('shape_threshold_m')" help="Default 30.">
          <UInput v-model="draft.shape_threshold_m" size="sm" inputmode="decimal" class="w-full" />
        </UFormField>
      </div>
    </fieldset>

    <p v-if="editing" class="ag__note">Request headers, credentials and serving pins in the file are kept as they are. Edit those in the file itself.</p>

    <div v-if="errors.general.length" class="ag__bad" role="alert">
      <p v-for="(m, i) in errors.general" :key="i">{{ m }}</p>
    </div>

    <div class="ag__actions">
      <UButton label="Close" color="neutral" variant="ghost" size="sm" @click="emit('close')" />
      <UButton type="submit" :label="editing ? 'Save' : 'Create'" icon="i-lucide-save" size="sm" :loading="busy" :disabled="!!nameProblem" />
    </div>
  </form>
</template>

<style scoped>
.ag { display: flex; flex-direction: column; gap: 14px; }
.ag__row { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 480px) { .ag__row { grid-template-columns: 1fr; } }
.ag__set { display: flex; flex-direction: column; gap: 14px; border: 0; border-top: 1px solid var(--color-hair); padding: 10px 0 0; min-width: 0; }
.ag__legend { padding: 0 8px 0 0; font-size: 10px; letter-spacing: 0.06em; text-transform: uppercase; color: var(--color-dim); }
.ag__note { font-size: 10px; line-height: 1.6; color: var(--color-dim); }
.ag__bad { font-size: 11px; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; }
.ag__actions { display: flex; justify-content: flex-end; gap: 8px; padding-top: 6px; border-top: 1px solid var(--color-hair); }
</style>
