<script setup lang="ts">
// The experiment builder, for a new experiment (doc = null) and for a saved one.
// It edits a deep copy, so keys it does not know about are saved back untouched.
import type { ExperimentDoc, ExperimentJson, ExperimentPlan, Job, TrainOptions } from '~/types/api'
import { ApiError } from '~/composables/useApi'
import { toFormErrors, type FormErrors } from '~/utils/fieldErrors'

const props = defineProps<{ doc: ExperimentDoc | null; options: TrainOptions }>()
const api = useApi()
const router = useRouter()
const route = useRoute()
const { isViewer } = useSession()
const { data: list } = useExperimentList()
const { data: datasetList, status: datasetStatus } = useTrainDatasets()
const datasets = computed(() => datasetList.value?.datasets ?? null)
const availability = computed(() => featureAvailability(draft.value.data.datasets, datasets.value))

const isNew = computed(() => props.doc === null)
const draft = ref<ExperimentJson>(cloneDeep(props.doc?.experiment ?? blankExperiment(props.options)))
const snapshot = ref(props.doc ? JSON.stringify(props.doc.experiment) : null)
const yaml = ref<string | null>(props.doc?.yaml ?? null)
const dirty = computed(() => snapshot.value === null || JSON.stringify(draft.value) !== snapshot.value)
const readonly = computed(() => isViewer.value)

const taken = computed(() => (list.value?.experiments ?? []).map((e) => e.name))
const nameError = ref<string | null>(null)
const errors = ref<FormErrors>({ fields: {}, general: [] })
const busy = ref(false)
const savedAt = ref<string | null>(null)

const fields = computed(() => errors.value.fields)
const none: readonly string[] = []

async function save() {
  if (busy.value || readonly.value) return
  nameError.value = isNew.value ? nameProblem(draft.value.name, taken.value) : null
  if (nameError.value) return
  busy.value = true
  errors.value = { fields: {}, general: [] }
  try {
    const payload = toPayload(draft.value)
    const saved = await api.saveExperiment(payload.name, payload)
    draft.value = cloneDeep(saved.experiment)
    snapshot.value = JSON.stringify(saved.experiment)
    yaml.value = saved.yaml
    plan.value = null
    savedAt.value = saved.modified_at
    await refreshNuxtData('experiments')
    if (isNew.value) await router.replace(`/train/${encodeURIComponent(saved.name)}`)
  } catch (e) {
    if (e instanceof ApiError && e.status === 422) errors.value = toFormErrors(withSubPaths(e.detail), EXPERIMENT_FIELDS)
    else errors.value = { fields: {}, general: [e instanceof ApiError ? e.message : 'Could not save the experiment.'] }
  } finally {
    busy.value = false
  }
}

// ── plan ──
const plan = ref<ExperimentPlan | null>(null)
const planError = ref<string | null>(null)
const planBusy = ref(false)
async function checkPlan() {
  if (!props.doc || planBusy.value) return
  planBusy.value = true
  planError.value = null
  try {
    plan.value = await api.getExperimentPlan(props.doc.name)
  } catch (e) {
    planError.value = e instanceof ApiError ? ((e.status === 422 && detailText(e.detail)) || e.message) : 'Could not read the plan.'
  } finally {
    planBusy.value = false
  }
}

// ── run ──
const runOpen = ref(false)
const blockedReason = computed(() =>
  props.options.available ? (props.options.can_run ? null : (props.options.registry.reason ?? 'Runs are not available on this server.')) : (props.options.reason ?? 'Training is not installed on this server.')
)
const canRun = computed(() => !isNew.value && !dirty.value && !blockedReason.value)
const runTitle = computed(() => (dirty.value ? 'Save your changes first.' : isNew.value ? 'Save the experiment first.' : undefined))

onMounted(() => {
  if (!props.doc) return
  if (route.query.plan === '1') checkPlan()
  if (route.query.run === '1' && !isViewer.value && !blockedReason.value) runOpen.value = true
})

// Leaving with unsaved changes asks first.
onBeforeRouteLeave(() => (dirty.value && !readonly.value && !busy.value ? window.confirm('Leave without saving your changes?') : true))
function onUnload(e: BeforeUnloadEvent) {
  if (dirty.value && !readonly.value) e.preventDefault()
}
onMounted(() => window.addEventListener('beforeunload', onUnload))
onBeforeUnmount(() => window.removeEventListener('beforeunload', onUnload))

function started(job: Job) {
  runOpen.value = false
  router.push(`/jobs/${job.id}`)
}
</script>

<template>
  <div class="bld">
    <NuxtLink to="/train" class="bld__back"><UIcon name="i-lucide-arrow-left" class="size-3" aria-hidden="true" /> Experiments</NuxtLink>
    <div class="bld__head">
      <h1 class="sec-h flex-1 !my-0 min-w-0">{{ isNew ? 'New experiment' : doc!.name }}</h1>
      <span v-if="!isNew && !readonly" class="bld__state" :class="{ 'bld__state--dirty': dirty }" role="status">
        {{ dirty ? 'Unsaved changes' : 'Saved' }}
      </span>
      <ShellReadOnly v-if="readonly" what="Editing and running experiments" />
      <template v-else>
        <UButton label="Run" icon="i-lucide-play" size="xs" color="neutral" variant="outline" :disabled="!canRun" :title="runTitle" @click="runOpen = true" />
        <UButton label="Save" icon="i-lucide-save" size="xs" :loading="busy" :disabled="!dirty" @click="save" />
      </template>
    </div>

    <UAlert v-if="blockedReason" color="neutral" variant="subtle" title="Runs are not available here." :description="blockedReason" class="mb-3" />
    <UAlert v-if="errors.general.length" color="error" variant="subtle" title="The experiment was not saved." class="mb-3">
      <template #description>
        <p v-for="(m, i) in errors.general" :key="i">{{ m }}</p>
      </template>
    </UAlert>

    <div class="bld__grid">
      <form class="bld__main" novalidate @submit.prevent="save">
        <TrainDataFields v-model="draft" :datasets="datasets" :datasets-loading="datasetStatus === 'pending'" :name-locked="!isNew" :readonly="readonly" :targets="options.targets" :errors="fields" :name-error="nameError" />
        <TrainModelFields v-model="draft.model" :families="options.families" :readonly="readonly" :errors="fields.model ?? none" />
        <TrainFeatureFields v-model="draft.features" :all="options.features" :availability="availability" :readonly="readonly" :errors="fields.features ?? none" />
        <TrainSplitFields v-model="draft" :split-kinds="options.split_kinds" :baselines="options.baselines" :readonly="readonly" :errors="fields" />
      </form>
      <TrainSidePanel :yaml="yaml" :plan="plan" :plan-error="planError" :plan-busy="planBusy" :can-plan="!isNew" @plan="checkPlan" />
    </div>

    <USlideover v-if="!readonly && doc" v-model:open="runOpen" title="Run experiment" description="Trains a model on the Studio server as a job.">
      <template #body>
        <LazyTrainRunForm v-if="runOpen" :name="doc.name" :options="options" @created="started" @close="runOpen = false" />
      </template>
    </USlideover>
  </div>
</template>

<style scoped>
.bld { padding: 12px 12px 48px; }
.bld__back { display: inline-flex; align-items: center; gap: 6px; font-size: 11px; color: var(--color-dim); margin-bottom: 8px; }
.bld__back:hover { color: var(--color-main); }
.bld__head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; margin-bottom: 12px; }
.bld__state { font-size: 11px; color: var(--color-dim); }
.bld__state--dirty { color: var(--color-warn); }
.bld__grid { display: grid; gap: 12px; grid-template-columns: minmax(0, 1fr); align-items: start; }
@media (min-width: 1100px) { .bld__grid { grid-template-columns: minmax(0, 1fr) 24rem; } .bld__grid > :last-child { position: sticky; top: 12px; } }
.bld__main { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
</style>
