<script setup lang="ts">
// Run a saved experiment as a train.run job. Reads the plan first, so it can say what
// the run will write and ask for `overwrite` when that artifact already exists.
import type { ExperimentPlan, Job, TrainOptions } from '~/types/api'
import { ApiError } from '~/composables/useApi'
import { toFormErrors } from '~/utils/fieldErrors'

const props = defineProps<{ name: string; options: TrainOptions | null }>()
const emit = defineEmits<{ created: [job: Job]; close: [] }>()
const api = useApi()

const plan = ref<ExperimentPlan | null>(null)
const loadError = ref<string | null>(null)
const overwrite = ref(false)
const track = ref(false)
const busy = ref(false)
const problem = ref<string | null>(null)

onMounted(async () => {
  try {
    plan.value = await api.getExperimentPlan(props.name)
  } catch (e) {
    loadError.value = e instanceof ApiError ? ((e.status === 422 && detailText(e.detail)) || e.message) : 'Could not read the plan.'
  }
})

const blocked = computed(() => (plan.value ? !plan.value.can_run : false))
const needsOverwrite = computed(() => !!plan.value?.artifact_exists)
const missing = computed(() => (plan.value?.datasets ?? []).filter((d) => !d.found).map((d) => d.name))
const ready = computed(() => !!plan.value && !blocked.value && (!needsOverwrite.value || overwrite.value) && !busy.value)

async function submit() {
  if (!ready.value) return
  busy.value = true
  problem.value = null
  try {
    const job = await api.createJob({
      kind: 'train.run',
      label: null,
      config: { experiment: props.name, overwrite: overwrite.value, track: track.value }
    })
    emit('created', job)
  } catch (e) {
    if (e instanceof ApiError && e.status === 422) {
      const f = toFormErrors(e.detail, ['experiment', 'overwrite', 'track'])
      problem.value = [...f.general, ...Object.values(f.fields).flat()].map(plainProblem).join(' ')
    } else problem.value = e instanceof ApiError ? e.message : 'Could not start the run.'
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <form class="rf" novalidate @submit.prevent="submit">
    <p class="rf__what">
      Trains <b>{{ name }}</b> on the Studio server and saves the model to the registry. You can follow the run in Jobs.
    </p>

    <p v-if="loadError" class="rf__bad" role="alert">{{ loadError }}</p>
    <div v-else-if="!plan" class="skel w-48" aria-busy="true" />
    <template v-else>
      <dl>
        <div class="kv-row"><dt class="k">artifact</dt><dd class="v">{{ plan.artifact_id }}</dd></div>
        <div class="kv-row"><dt class="k">registry</dt><dd class="v">{{ plan.registry.uri }}</dd></div>
      </dl>
      <p v-if="plan.artifact_exists" class="rf__warn">This artifact already exists. Running replaces it.</p>
      <p v-if="missing.length" class="rf__warn">Not found: {{ missing.join(', ') }}.</p>
      <p v-if="blocked" class="rf__bad" role="alert">This experiment cannot run here{{ plan.reason ? `: ${plan.reason}` : '.' }}</p>

      <label v-if="needsOverwrite" class="rf__check">
        <input v-model="overwrite" type="checkbox" class="rf__box">
        <span>Replace the existing artifact</span>
      </label>
      <label v-if="options?.tracking" class="rf__check">
        <input v-model="track" type="checkbox" class="rf__box">
        <span>Also log this run to the tracking server</span>
      </label>
    </template>

    <p v-if="problem" class="rf__bad" role="alert">{{ problem }}</p>

    <div class="rf__actions">
      <UButton label="Close" color="neutral" variant="ghost" size="sm" @click="emit('close')" />
      <UButton type="submit" label="Run" icon="i-lucide-play" size="sm" :loading="busy" :disabled="!ready" />
    </div>
  </form>
</template>

<style scoped>
.rf { display: flex; flex-direction: column; gap: 14px; }
.rf__what { font-size: 12px; line-height: 1.65; color: var(--color-main); padding: 8px 10px; border-left: 2px solid var(--color-accent); background: var(--color-raise); overflow-wrap: anywhere; }
.rf__what b { color: var(--color-bright); font-weight: 600; }
.rf__warn { font-size: 11px; line-height: 1.6; color: var(--color-main); border-left: 2px solid var(--color-warn); padding: 4px 10px; }
.rf__bad { font-size: 11px; line-height: 1.6; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; }
.rf__check { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--color-main); cursor: pointer; }
.rf__box { accent-color: var(--color-accent); }
.rf__actions { display: flex; justify-content: flex-end; gap: 8px; padding-top: 6px; border-top: 1px solid var(--color-hair); }
</style>
