<script setup lang="ts">
// Builder sections Identity and Data.
import type { ExperimentJson, NamedOption, TrainDataset } from '~/types/api'

const props = defineProps<{
  nameLocked: boolean
  readonly: boolean
  targets: readonly NamedOption[]
  datasets: readonly TrainDataset[] | null
  datasetsLoading: boolean
  errors: Readonly<Record<string, readonly string[]>>
  nameError: string | null
}>()
const draft = defineModel<ExperimentJson>({ required: true })

const FIELD_UI = { label: 'field-label !mb-1', help: 'text-[10px] text-dim', error: 'text-[11px]' }
const err = (k: string) => (props.errors[k]?.length ? props.errors[k]!.join('; ') : undefined)

function patch<K extends keyof ExperimentJson>(key: K, value: ExperimentJson[K]) {
  draft.value = { ...draft.value, [key]: value }
}
function patchData(value: Partial<ExperimentJson['data']>) {
  patch('data', { ...draft.value.data, ...value })
}
const chosenDatasets = computed(() => draft.value.data.datasets)
const registered = computed(() => new Set((props.datasets ?? []).map((d) => d.name)))
const unregistered = computed(() => chosenDatasets.value.filter((n) => !registered.value.has(n)))
function toggleDataset(name: string) {
  const on = chosenDatasets.value.includes(name)
  patchData({ datasets: on ? chosenDatasets.value.filter((n) => n !== name) : [...chosenDatasets.value, name] })
}
const routes = computed({
  get: () => draft.value.data.routes ?? [],
  set: (v: string[]) => patchData({ routes: v })
})
</script>

<template>
  <section class="panel" aria-labelledby="bf-id">
    <div class="panel-header"><h2 id="bf-id" class="micro-label">Identity</h2></div>
    <div class="bf__body">
      <UFormField :ui="FIELD_UI" name="name" label="Name" required :error="nameError ?? err('name')"
        :help="nameLocked ? 'The name is the file name and the artifact id; it cannot change.' : 'Becomes the file name and the artifact id.'">
        <UInput :model-value="draft.name" size="sm" class="w-full" autocomplete="off" spellcheck="false"
          :disabled="nameLocked || readonly" @update:model-value="(v) => patch('name', String(v))" />
      </UFormField>
      <UFormField :ui="FIELD_UI" name="target" label="Target" required :error="err('target')" help="What the model predicts. Pick a suggestion or type another.">
        <UInput :model-value="draft.target" size="sm" class="w-full" autocomplete="off" spellcheck="false"
          :disabled="readonly" @update:model-value="(v) => patch('target', String(v))" />
        <div v-if="!readonly && targets.length" class="bf__sugg" role="group" aria-label="Target suggestions">
          <button v-for="t in targets" :key="t.name" type="button" class="chip" :class="{ on: draft.target === t.name }"
            :title="t.description" :aria-pressed="draft.target === t.name" @click="patch('target', t.name)">{{ t.name }}</button>
        </div>
      </UFormField>
    </div>
  </section>

  <section class="panel" aria-labelledby="bf-data">
    <div class="panel-header"><h2 id="bf-data" class="micro-label">Data</h2></div>
    <div class="bf__body">
      <p v-if="err('data')" class="bf__err" role="alert">{{ err('data') }}</p>
      <UFormField :ui="FIELD_UI" label="Sources" help="Agency source ids. At least one source or dataset is needed.">
        <TrainTagList :model-value="draft.data.sources" label="sources" :disabled="readonly" @update:model-value="(v) => patchData({ sources: v })" />
      </UFormField>
      <UFormField :ui="FIELD_UI" label="Datasets" :help="datasets?.length ? 'Registered frames. A live frame limits the features you can pick.' : 'Named datasets in the data catalog.'">
        <div v-if="datasetsLoading" class="skel w-48" aria-busy="true" />
        <div v-else-if="datasets?.length" class="bf__sugg" role="group" aria-label="Datasets">
          <button v-for="d in datasets" :key="d.name" type="button" class="chip" :class="{ on: chosenDatasets.includes(d.name) }"
            :title="datasetNote(d)" :aria-pressed="chosenDatasets.includes(d.name)" :disabled="readonly" @click="toggleDataset(d.name)">
            {{ d.name }}<span class="df__kind">{{ d.live ? 'live' : d.kind }}</span><span class="sr-only">, {{ datasetNote(d) }}</span>
          </button>
          <button v-for="n in unregistered" :key="n" type="button" class="chip on df__off" title="Not a registered frame. Click to remove."
            aria-pressed="true" :disabled="readonly" @click="toggleDataset(n)">
            {{ n }}<span class="df__kind">not registered</span>
          </button>
        </div>
        <template v-else>
          <TrainTagList :model-value="draft.data.datasets" label="datasets" :disabled="readonly" @update:model-value="(v) => patchData({ datasets: v })" />
          <p v-if="datasets && !datasets.length" class="bf__note">No frames are registered yet. Build one in Data, or type a dataset name.</p>
        </template>
      </UFormField>
      <div class="bf__row">
        <UFormField :ui="FIELD_UI" label="From" help="YYYY-MM-DD, optional.">
          <UInput :model-value="draft.data.start_date ?? ''" type="date" size="sm" class="w-full" :disabled="readonly"
            @update:model-value="(v) => patchData({ start_date: String(v) || null })" />
        </UFormField>
        <UFormField :ui="FIELD_UI" label="To" help="YYYY-MM-DD, optional.">
          <UInput :model-value="draft.data.end_date ?? ''" type="date" size="sm" class="w-full" :disabled="readonly"
            @update:model-value="(v) => patchData({ end_date: String(v) || null })" />
        </UFormField>
      </div>
      <UFormField :ui="FIELD_UI" label="Routes" help="Leave empty for all routes.">
        <TrainTagList v-model="routes" label="routes" :disabled="readonly" />
      </UFormField>
    </div>
  </section>
</template>

<style scoped>
.df__kind { font-size: 10px; color: var(--color-dim); }
.df__off { border-color: var(--color-warn); }
.chip:disabled { cursor: default; }
</style>
