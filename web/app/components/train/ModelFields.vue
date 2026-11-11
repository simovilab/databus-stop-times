<script setup lang="ts">
// Builder section Model: family and its parameters. A parameter that is a range or a
// set of choices is shown as a summary and kept exactly as it is.
import type { ExperimentJson, FamilyOption } from '~/types/api'

const props = defineProps<{
  families: readonly FamilyOption[]
  readonly: boolean
  errors: readonly string[]
}>()
const model = defineModel<ExperimentJson['model']>({ required: true })

const family = computed(() => props.families.find((f) => f.name === model.value.family))
const familyItems = computed(() => {
  const names = props.families.map((f) => f.name)
  const all = model.value.family && !names.includes(model.value.family) ? [...names, model.value.family] : names
  return all.map((n) => ({ label: n, value: n }))
})
const optionByName = computed(() => new Map((family.value?.params ?? []).map((p) => [p.name, p])))
// Saved params first (order kept), then options the file does not set yet are offered below.
const rows = computed(() => Object.keys(model.value.params))
const unset = computed(() => (family.value?.params ?? []).filter((p) => !(p.name in model.value.params)))

function setFamily(name: string) {
  const f = props.families.find((x) => x.name === name)
  model.value = { ...model.value, family: name, params: familyDefaults(f) }
}
function setParam(name: string, value: unknown) {
  model.value = { ...model.value, params: { ...model.value.params, [name]: value as never } }
}
function addParam(name: string) {
  const p = optionByName.value.get(name)
  setParam(name, p?.default === undefined ? null : p.default)
}
function dropParam(name: string) {
  const { [name]: _gone, ...rest } = model.value.params
  model.value = { ...model.value, params: rest }
}
</script>

<template>
  <section class="panel" aria-labelledby="bf-model">
    <div class="panel-header"><h2 id="bf-model" class="micro-label">Model</h2></div>
    <div class="bf__body">
      <UFormField :ui="{ label: 'field-label !mb-1', error: 'text-[11px]' }" label="Family" required :error="errors.length ? errors.join('; ') : undefined">
        <USelect :model-value="model.family" :items="familyItems" size="sm" class="w-full" :disabled="readonly"
          aria-label="Model family" @update:model-value="(v) => setFamily(String(v))" />
      </UFormField>
      <p v-if="family?.description" class="bf__note">{{ family.description }}</p>
      <p v-if="!readonly && family" class="bf__note">Changing the family replaces the parameters with that family's defaults.</p>

      <div class="field-label !mb-0">Parameters</div>
      <p v-if="!rows.length" class="bf__note">This model takes no parameters here.</p>
      <ul v-else class="bf__params">
        <TrainParamRow
          v-for="k in rows"
          :key="k"
          :name="k"
          :value="model.params[k]"
          :option="optionByName.get(k)"
          :readonly="readonly"
          @update="(v) => setParam(k, v)"
          @drop="dropParam(k)"
        />
      </ul>
      <div v-if="!readonly && unset.length" class="bf__unset">
        <span class="bf__note">Not set:</span>
        <button v-for="p in unset" :key="p.name" type="button" class="chip" :title="p.description" @click="addParam(p.name)">+ {{ p.name }}</button>
      </div>
    </div>
  </section>
</template>
