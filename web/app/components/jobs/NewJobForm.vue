<script setup lang="ts">
// Start a job. Only `val.replay` has a form so far; other kinds are listed with
// the server's reason they are not available. Field errors come from the server (422).
import type { Job, JobKind, KindCapability, Source } from '~/types/api'
import { ApiError } from '~/composables/useApi'
import { toFormErrors, type FormErrors } from '~/utils/fieldErrors'

const emit = defineEmits<{ created: [job: Job]; close: [] }>()
const api = useApi()

const FIELDS = ['label', 'source', 'archive', 'gtfs', 'archive_tu', 'start', 'end', 'routes', 'predictors', 'seed'] as const

const { data: caps, error: capsError } = useAsyncData('capabilities', () => api.getCapabilities())
const { data: sources } = useAsyncData<Source[]>('sources', () => api.getSources(), { default: () => [] })

// Training runs start from an experiment (Train); dataset builds, diagnosis and compaction have forms in Data.
const DATA_OR_TRAIN: readonly JobKind[] = ['train.run', 'data.arrivals', 'data.frame', 'data.diagnose', 'record.compact']
const availableKinds = computed<KindCapability[]>(() => (caps.value?.jobs ?? []).filter((k) => k.available && !DATA_OR_TRAIN.includes(k.kind)))
const laterKinds = computed<KindCapability[]>(() => (caps.value?.jobs ?? []).filter((k) => !k.available && !DATA_OR_TRAIN.includes(k.kind)))
const kind = ref<JobKind>('val.replay')
const kindCap = computed(() => availableKinds.value.find((k) => k.kind === kind.value))
// Form fields in the console's own type scale.
const FIELD_UI = { label: 'field-label !mb-1', help: 'text-[10px] text-dim', error: 'text-[11px]' }

const form = reactive({
  label: '',
  source: '',
  archive: '',
  gtfs: '',
  archive_tu: '',
  start: '',
  end: '',
  routes: '',
  predictors: '',
  seed: ''
})
watch(sources, (s) => {
  if (!form.source && s.length) form.source = s[0]!.name
}, { immediate: true })

const errors = ref<FormErrors>({ fields: {}, general: [] })
const busy = ref(false)

function list(text: string): string[] {
  return text.split(/[\s,]+/).map((s) => s.trim()).filter(Boolean)
}

function config(): Record<string, unknown> {
  // Empty fields are left out, so the server answers "field required" rather than a pattern error.
  const c: Record<string, unknown> = {}
  if (form.source) c.source = form.source
  if (form.archive.trim()) c.archive = form.archive.trim()
  if (form.gtfs.trim()) c.gtfs = form.gtfs.trim()
  if (form.archive_tu.trim()) c.archive_tu = form.archive_tu.trim()
  if (form.start.trim()) c.start = form.start.trim()
  if (form.end.trim()) c.end = form.end.trim()
  const routes = list(form.routes)
  if (routes.length) c.routes = routes
  const predictors = list(form.predictors)
  if (predictors.length) c.predictors = predictors
  // Sent as typed; the server says if it is not an integer.
  if (form.seed.trim()) c.seed = /^-?\d+$/.test(form.seed.trim()) ? Number(form.seed.trim()) : form.seed.trim()
  return c
}

function err(field: (typeof FIELDS)[number]): string | undefined {
  const m = errors.value.fields[field]
  return m?.length ? m.join('; ') : undefined
}

async function submit() {
  busy.value = true
  errors.value = { fields: {}, general: [] }
  try {
    const job = await api.createJob({ kind: kind.value, label: form.label.trim() || null, config: config() })
    emit('created', job)
  } catch (e) {
    if (e instanceof ApiError && e.status === 422) errors.value = toFormErrors(e.detail, FIELDS)
    else errors.value = { fields: {}, general: [e instanceof ApiError ? e.message : 'Could not start the job.'] }
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <form class="nj" novalidate @submit.prevent="submit">
    <UAlert v-if="capsError" color="error" variant="subtle" title="Could not read what this server can run." :description="capsError.message" />

    <fieldset class="nj__kinds">
      <legend class="field-label">Kind</legend>
      <label v-for="k in availableKinds" :key="k.kind" class="nj__kind" :class="{ on: kind === k.kind }">
        <input v-model="kind" type="radio" name="kind" :value="k.kind" class="sr-only" >
        <span class="nj__kind-name">{{ JOB_KIND_LABEL[k.kind] }}</span>
        <span class="nj__kind-id">{{ k.kind }}</span>
      </label>
    </fieldset>
    <p class="nj__later">To train a model, run a saved experiment from <NuxtLink to="/train" class="text-accent hover:underline">Train</NuxtLink>.</p>
    <p class="nj__later">
      To build arrivals or a training frame, diagnose a dataset or compact recordings, use
      <NuxtLink to="/data" class="text-accent hover:underline">Data</NuxtLink>.
    </p>
    <p v-if="laterKinds.length" class="nj__later">
      Not available on this server yet: {{ laterKinds.map((k) => JOB_KIND_LABEL[k.kind].toLowerCase()).join(', ') }}.
    </p>

    <template v-if="kind === 'val.replay' && kindCap?.available">
      <p class="nj__lede">
        Replays recorded vehicle positions through the predictors and scores every prediction against the actual arrival.
        Datasets are named as registered with <code>stoptimes data add</code>.
      </p>

      <UFormField :ui="FIELD_UI" label="Label" name="label" :error="err('label')" help="Optional. Shown in the jobs list.">
        <UInput size="sm" v-model="form.label" maxlength="120" placeholder="e.g. october replay" class="w-full" />
      </UFormField>

      <UFormField :ui="FIELD_UI" label="Source" name="source" required :error="err('source')">
        <USelect size="sm" v-model="form.source" :items="sources.map((s) => s.name)" class="w-full" />
      </UFormField>

      <div class="nj__row">
        <UFormField :ui="FIELD_UI" label="Archive" name="archive" required :error="err('archive')" help="Vehicle positions dataset">
          <UInput size="sm" v-model="form.archive" autocomplete="off" spellcheck="false" class="w-full" />
        </UFormField>
        <UFormField :ui="FIELD_UI" label="GTFS" name="gtfs" required :error="err('gtfs')" help="Static schedule dataset">
          <UInput size="sm" v-model="form.gtfs" autocomplete="off" spellcheck="false" class="w-full" />
        </UFormField>
      </div>

      <UFormField :ui="FIELD_UI" label="Trip updates archive" name="archive_tu" :error="err('archive_tu')" help="Optional. Adds the agency's own predictions as the baseline to beat.">
        <UInput size="sm" v-model="form.archive_tu" autocomplete="off" spellcheck="false" class="w-full" />
      </UFormField>

      <div class="nj__row">
        <UFormField :ui="FIELD_UI" label="From" name="start" :error="err('start')" help="Empty: from the start of the archive">
          <UInput size="sm" v-model="form.start" placeholder="YYYY-MM-DD" class="w-full" />
        </UFormField>
        <UFormField :ui="FIELD_UI" label="To" name="end" :error="err('end')" help="Empty: to the end of the archive">
          <UInput size="sm" v-model="form.end" placeholder="YYYY-MM-DD" class="w-full" />
        </UFormField>
      </div>

      <UFormField :ui="FIELD_UI" label="Routes" name="routes" :error="err('routes')" help="Separate with commas or spaces. Empty: every route.">
        <UInput size="sm" v-model="form.routes" spellcheck="false" class="w-full" />
      </UFormField>

      <UFormField :ui="FIELD_UI" label="Predictors" name="predictors" :error="err('predictors')" help="Separate with commas or spaces. Empty: the replay's default set.">
        <UInput size="sm" v-model="form.predictors" spellcheck="false" class="w-full" />
      </UFormField>

      <UFormField :ui="FIELD_UI" label="Seed" name="seed" :error="err('seed')" help="Optional. Fixes sampling so a rerun gives the same numbers.">
        <UInput size="sm" v-model="form.seed" inputmode="numeric" class="w-40" />
      </UFormField>
    </template>

    <div v-if="errors.general.length" class="nj__general" role="alert">
      <p v-for="(m, i) in errors.general" :key="i">{{ m }}</p>
    </div>

    <div class="nj__actions">
      <UButton label="Close" color="neutral" variant="ghost" size="sm" @click="emit('close')" />
      <UButton type="submit" label="Start job" icon="i-lucide-play" size="sm" :loading="busy" :disabled="!kindCap?.available" />
    </div>
  </form>
</template>

<style scoped>
.nj { display: flex; flex-direction: column; gap: 14px; }
.nj__kinds { display: grid; gap: 1px; background: var(--color-line); border: 1px solid var(--color-line); }
.nj__kind { display: grid; grid-template-columns: 1fr auto; gap: 0 10px; padding: 6px 10px; background: var(--color-panel); cursor: pointer; font-size: 12px; }
.nj__kind.on { background: var(--color-accent-wash); box-shadow: inset 2px 0 0 var(--color-accent); }
.nj__kind:has(input:focus-visible) { outline: 1px solid var(--color-accent); outline-offset: -1px; }
.nj__kind-name { color: var(--color-bright); }
.nj__kind-id { font-size: 10px; color: var(--color-dim); align-self: center; }
.nj__kind.on .nj__kind-id { color: var(--color-main); }
.nj__later { font-size: 10px; line-height: 1.6; color: var(--color-dim); margin-top: -6px; }
.nj__lede { font-size: 11px; line-height: 1.65; color: var(--color-main); }
.nj__lede code { color: var(--color-bright); }
.nj__row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
@media (max-width: 480px) { .nj__row { grid-template-columns: 1fr; } }
.nj__general { font-size: 11px; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; }
.nj__actions { display: flex; justify-content: flex-end; gap: 8px; padding-top: 6px; border-top: 1px solid var(--color-hair); }
</style>
