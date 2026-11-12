<script setup lang="ts">
// Register a dataset (`stoptimes data add`). Field errors come from the server (422 / string detail).
import { ApiError } from '~/composables/useApi'
import { toFormErrors, type FormErrors } from '~/utils/fieldErrors'
import type { DatasetFormat, DatasetRegister } from '~/types/api'
import { DATASET_NAME_PATTERN, RESERVED_DATASET_NAMES } from '~/types/api'

const emit = defineEmits<{ registered: [name: string]; close: [] }>()
const api = useApi()
const { data: options } = useDataOptions()
const { data: caps } = useCapabilities()

const FIELDS = ['name', 'location', 'url', 'file', 'source', 'kind', 'format', 'observation_kind', 'mapping', 'start_date', 'end_date', 'overwrite'] as const
const FIELD_UI = { label: 'field-label !mb-1', help: 'text-[10px] text-dim', error: 'text-[11px]' }

const KINDS = [
  { label: 'Observations (recorded feed)', value: 'observations' },
  { label: 'Arrivals (built)', value: 'arrivals' },
  { label: 'Static (GTFS schedule)', value: 'static' }
] as const
const OBS_KINDS = [
  { label: 'Vehicle positions', value: 'vehicle_position' },
  { label: 'Trip updates', value: 'trip_update' }
] as const
const WAYS = [
  { label: 'Server path', value: 'path' },
  { label: 'Upload a zip', value: 'upload' },
  { label: 'From a URL', value: 'url' }
] as const
const AUTO = 'auto'

const draft = ref({
  name: '',
  location: '',
  source: '',
  kind: 'observations' as 'observations' | 'arrivals' | 'static',
  format: AUTO as string,
  observation_kind: 'vehicle_position' as 'vehicle_position' | 'trip_update',
  mapping: '',
  start_date: '',
  end_date: '',
  overwrite: false
})
const formats = computed(() => [{ label: 'Detect from the location', value: AUTO }, ...(options.value?.formats ?? []).map((f) => ({ label: f, value: f }))])
const sources = computed(() => options.value?.sources ?? [])
watch(sources, (s) => { if (!draft.value.source && s.length) draft.value.source = s[0]! }, { immediate: true })

const way = ref<'path' | 'upload' | 'url'>('path')
const zip = ref<File | null>(null)
const zipUrl = ref('')
const progress = ref<number | null>(null)
const intake = ref<{ tooBig: string | null } | null>(null)
const isStatic = computed(() => draft.value.kind === 'static')
const byPath = computed(() => !isStatic.value || way.value === 'path')
const isObs = computed(() => draft.value.kind === 'observations')
const showMapping = computed(() => isObs.value && draft.value.format === 'avl_csv')
const showDates = computed(() => isObs.value && draft.value.format === 'archive_parquet')

const errors = ref<FormErrors>({ fields: {}, general: [] })
const busy = ref(false)

const nameProblem = computed(() => {
  const n = draft.value.name.trim()
  if (!n) return null
  if (RESERVED_DATASET_NAMES.includes(n)) return `"${n}" is used by a page of this section. Choose another name.`
  if (!DATASET_NAME_PATTERN.test(n)) return 'Use letters, digits and . _ : - only, starting with a letter or digit.'
  return null
})

function err(field: (typeof FIELDS)[number]): string | undefined {
  const m = errors.value.fields[field]
  return m?.length ? m.join('; ') : undefined
}

function body(): Record<string, unknown> {
  // Empty fields are left out, so the server answers "field required" rather than a pattern error.
  const b: Record<string, unknown> = { kind: draft.value.kind, overwrite: draft.value.overwrite }
  if (draft.value.name.trim()) b.name = draft.value.name.trim()
  if (draft.value.location.trim()) b.location = draft.value.location.trim()
  if (draft.value.source.trim()) b.source = draft.value.source.trim()
  if (isObs.value) {
    b.observation_kind = draft.value.observation_kind
    if (draft.value.format !== AUTO) b.format = draft.value.format as DatasetFormat
    if (showMapping.value && draft.value.mapping.trim()) b.mapping = draft.value.mapping.trim()
    if (showDates.value && draft.value.start_date) b.start_date = draft.value.start_date
    if (showDates.value && draft.value.end_date) b.end_date = draft.value.end_date
  }
  return b
}

async function create() {
  const d = draft.value
  const opts = { source: d.source.trim(), overwrite: d.overwrite }
  if (isStatic.value && way.value === 'upload' && zip.value) {
    progress.value = 0
    return api.uploadDataset(d.name.trim(), zip.value, opts, (f) => { progress.value = f })
  }
  if (isStatic.value && way.value === 'url') {
    return api.fetchDataset({ name: d.name.trim(), source: opts.source, url: zipUrl.value.trim(), overwrite: d.overwrite })
  }
  return api.registerDataset(body() as unknown as DatasetRegister)
}

async function submit() {
  if (busy.value || nameProblem.value) return
  errors.value = { fields: {}, general: [] }
  if (isStatic.value && way.value === 'upload' && !zip.value) {
    errors.value = { fields: { file: ['Choose a zip file first.'] }, general: [] }
    return
  }
  if (isStatic.value && way.value === 'upload' && intake.value?.tooBig) return
  busy.value = true
  try {
    const created = await create()
    await refreshDatasets()
    emit('registered', created.name)
  } catch (e) {
    if (e instanceof ApiError && e.status === 422) errors.value = toFormErrors(e.detail, FIELDS)
    else errors.value = { fields: {}, general: [e instanceof ApiError ? e.message : 'Could not register the dataset.'] }
  } finally {
    busy.value = false
    progress.value = null
  }
}
</script>

<template>
  <form class="rg" novalidate @submit.prevent="submit">
    <UFormField :ui="FIELD_UI" label="Name" name="name" required :error="nameProblem ?? err('name')" help="What replays and experiments call this dataset.">
      <UInput v-model="draft.name" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
    </UFormField>

    <UFormField v-if="isStatic" :ui="FIELD_UI" name="way">
      <URadioGroup v-model="way" :items="[...WAYS]" orientation="horizontal" size="sm" legend="How to add the static GTFS" />
    </UFormField>

    <UFormField v-if="byPath" :ui="FIELD_UI" label="Location" name="location" required :error="err('location')" help="A path, an s3:// URI or a feed URL. It is read from there; nothing is copied.">
      <UInput v-model="draft.location" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
    </UFormField>

    <DataStaticIntake
      v-if="isStatic && !byPath" ref="intake" v-model:file="zip" v-model:url="zipUrl" :mode="way as 'upload' | 'url'"
      :max-mb="way === 'upload' ? (caps?.max_upload_mb ?? null) : null" :file-error="err('file')" :url-error="err('url')" :progress="progress"
    />

    <UFormField :ui="FIELD_UI" label="Source" name="source" required :error="err('source')" help="The agency this data belongs to.">
      <USelect v-if="sources.length" v-model="draft.source" size="sm" :items="sources" class="w-full" />
      <UInput v-else v-model="draft.source" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
      <p v-if="!sources.length && options" class="rg__none">No agencies yet. <NuxtLink to="/data/agencies" class="text-accent hover:underline">Add one</NuxtLink>, or type a name.</p>
    </UFormField>

    <div class="rg__row">
      <UFormField :ui="FIELD_UI" label="Kind" name="kind" :error="err('kind')">
        <USelect v-model="draft.kind" size="sm" :items="[...KINDS]" class="w-full" />
      </UFormField>
      <UFormField v-if="isObs" :ui="FIELD_UI" label="Feed" name="observation_kind" :error="err('observation_kind')">
        <USelect v-model="draft.observation_kind" size="sm" :items="[...OBS_KINDS]" class="w-full" />
      </UFormField>
    </div>

    <template v-if="isObs">
      <UFormField :ui="FIELD_UI" label="Format" name="format" :error="err('format')">
        <USelect v-model="draft.format" size="sm" :items="formats" class="w-full" />
      </UFormField>
      <UFormField v-if="showMapping" :ui="FIELD_UI" label="Column mapping" name="mapping" :error="err('mapping')" help="Path of the YAML that maps the CSV columns.">
        <UInput v-model="draft.mapping" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
      </UFormField>
      <div v-if="showDates" class="rg__row">
        <UFormField :ui="FIELD_UI" label="From" name="start_date" :error="err('start_date')" help="Optional">
          <UInput v-model="draft.start_date" type="date" size="sm" class="w-full" />
        </UFormField>
        <UFormField :ui="FIELD_UI" label="To" name="end_date" :error="err('end_date')" help="Optional">
          <UInput v-model="draft.end_date" type="date" size="sm" class="w-full" />
        </UFormField>
      </div>
    </template>

    <label class="rg__check">
      <input v-model="draft.overwrite" type="checkbox" class="rg__box">
      <span>Replace an entry with the same name</span>
    </label>
    <p v-if="err('overwrite')" class="rg__bad" role="alert">{{ err('overwrite') }}</p>

    <div v-if="errors.general.length" class="rg__bad" role="alert">
      <p v-for="(m, i) in errors.general" :key="i">{{ m }}</p>
    </div>

    <div class="rg__actions">
      <UButton label="Close" color="neutral" variant="ghost" size="sm" @click="emit('close')" />
      <UButton type="submit" :label="isStatic && way !== 'path' ? (way === 'upload' ? 'Upload' : 'Fetch') : 'Register'" :icon="isStatic && way === 'upload' ? 'i-lucide-upload' : 'i-lucide-database'" size="sm" :loading="busy" :disabled="!!nameProblem" />
    </div>
  </form>
</template>

<style scoped>
.rg { display: flex; flex-direction: column; gap: 14px; }
.rg__row { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 12px; }
@media (max-width: 480px) { .rg__row { grid-template-columns: 1fr; } }
.rg__check { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--color-main); cursor: pointer; }
.rg__box { accent-color: var(--color-accent); }
.rg__none { margin-top: 4px; font-size: 10px; color: var(--color-dim); }
.rg__bad { font-size: 11px; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; }
.rg__actions { display: flex; justify-content: flex-end; gap: 8px; padding-top: 6px; border-top: 1px solid var(--color-hair); }
</style>
