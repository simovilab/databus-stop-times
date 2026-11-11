<script setup lang="ts">
// Builder sections Split, Seed, Tags and Baselines.
import type { ExperimentJson, NamedOption } from '~/types/api'

const props = defineProps<{
  splitKinds: readonly string[]
  baselines: readonly NamedOption[]
  readonly: boolean
  errors: Readonly<Record<string, readonly string[]>>
}>()
const draft = defineModel<ExperimentJson>({ required: true })

const FIELD_UI = { label: 'field-label !mb-1', help: 'text-[10px] text-dim', error: 'text-[11px]' }
const err = (k: string) => (props.errors[k]?.length ? props.errors[k]!.join('; ') : undefined)
const kfold = computed(() => draft.value.split.kind === 'kfold')

const baselineNames = computed(() => {
  const known = props.baselines.map((b) => b.name)
  return [...known, ...draft.value.baselines.filter((b) => !known.includes(b))]
})
const baselineNote = (n: string) => props.baselines.find((b) => b.name === n)?.description

function patchSplit(value: Partial<ExperimentJson['split']>) {
  draft.value = { ...draft.value, split: { ...draft.value.split, ...value } }
}
function num(v: string | number): number | undefined {
  const t = String(v).trim()
  return t === '' || Number.isNaN(Number(t)) ? undefined : Number(t)
}
function toggleBaseline(n: string) {
  const on = draft.value.baselines.includes(n)
  draft.value = { ...draft.value, baselines: on ? draft.value.baselines.filter((b) => b !== n) : [...draft.value.baselines, n] }
}
const tags = computed({
  get: () => draft.value.outputs.tags,
  set: (v: string[]) => (draft.value = { ...draft.value, outputs: { ...draft.value.outputs, tags: v } })
})
</script>

<template>
  <section class="panel" aria-labelledby="bf-split">
    <div class="panel-header"><h2 id="bf-split" class="micro-label">Split and seed</h2></div>
    <div class="bf__body">
      <p v-if="err('split')" class="bf__err" role="alert">{{ err('split') }}</p>
      <div class="flex flex-wrap gap-1" role="group" aria-label="Split kind">
        <button v-for="k in splitKinds" :key="k" type="button" class="chip" :class="{ on: draft.split.kind === k }"
          :aria-pressed="draft.split.kind === k" :disabled="readonly" @click="draft = { ...draft, split: setSplitKind(draft.split, k as never) }">
          {{ splitLabel(k) }}
        </button>
      </div>
      <div v-if="kfold" class="bf__row">
        <UFormField :ui="FIELD_UI" label="Folds" help="2 or more.">
          <UInput :model-value="draft.split.n_folds" type="number" min="2" size="sm" class="w-full" :disabled="readonly"
            @update:model-value="(v) => patchSplit({ n_folds: num(v) })" />
        </UFormField>
      </div>
      <div v-else class="bf__row">
        <UFormField :ui="FIELD_UI" label="Train fraction" help="0 to 1.">
          <UInput :model-value="draft.split.train_fraction" type="number" min="0" max="1" step="0.05" size="sm" class="w-full" :disabled="readonly"
            @update:model-value="(v) => patchSplit({ train_fraction: num(v) })" />
        </UFormField>
        <UFormField :ui="FIELD_UI" label="Test fraction" help="Train plus test must not exceed 1.">
          <UInput :model-value="draft.split.test_fraction" type="number" min="0" max="1" step="0.05" size="sm" class="w-full" :disabled="readonly"
            @update:model-value="(v) => patchSplit({ test_fraction: num(v) })" />
        </UFormField>
      </div>
      <UFormField :ui="FIELD_UI" label="Seed" :error="err('seed')">
        <UInput :model-value="draft.seed" type="number" step="1" size="sm" class="w-40" :disabled="readonly"
          @update:model-value="(v) => (draft = { ...draft, seed: num(v) ?? 0 })" />
      </UFormField>
    </div>
  </section>

  <section class="panel" aria-labelledby="bf-out">
    <div class="panel-header"><h2 id="bf-out" class="micro-label">Tags and baselines</h2></div>
    <div class="bf__body">
      <p v-if="err('outputs')" class="bf__err" role="alert">{{ err('outputs') }}</p>
      <UFormField :ui="FIELD_UI" label="Tags" help="Stored on the model card.">
        <TrainTagList v-model="tags" label="tags" :disabled="readonly" />
      </UFormField>
      <fieldset class="sf__base">
        <legend class="field-label">Baselines</legend>
        <p v-if="err('baselines')" class="bf__err" role="alert">{{ err('baselines') }}</p>
        <label v-for="b in baselineNames" :key="b" class="sf__item" :title="baselineNote(b) || undefined">
          <input type="checkbox" class="sf__box" :checked="draft.baselines.includes(b)" :disabled="readonly" @change="toggleBaseline(b)">
          <span>{{ b }}</span>
          <span v-if="baselineNote(b)" class="sf__note">{{ baselineNote(b) }}</span>
        </label>
        <p v-if="!draft.baselines.length" class="bf__note">With none selected the model is scored alone.</p>
      </fieldset>
    </div>
  </section>
</template>

<style scoped>
.sf__base { border: 0; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 4px; }
.sf__item { display: flex; align-items: baseline; gap: 8px; font-size: 11px; color: var(--color-main); cursor: pointer; }
.sf__box { accent-color: var(--color-accent); align-self: center; }
.sf__note { color: var(--color-dim); font-size: 10px; }
</style>
