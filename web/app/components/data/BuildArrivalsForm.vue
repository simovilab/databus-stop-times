<script setup lang="ts">
// Arrivals: when each observed trip reached each stop. Starts a `data.arrivals` job.
import { DATASET_NAME_PATTERN, RESERVED_DATASET_NAMES } from '~/types/api'

const FIELDS = ['observations', 'static', 'source', 'name', 'overwrite'] as const
const FIELD_UI = { label: 'field-label !mb-1', help: 'text-[10px] text-dim', error: 'text-[11px]' }
const { data: options } = useDataOptions()
const { isViewer } = useSession()
const { busy, started, errors, err, submit } = useStartJob('data.arrivals', FIELDS)

const form = reactive({ observations: '', static: '', source: '', name: '', overwrite: false })
const o = computed(() => options.value)
watch(o, (v) => {
  if (!v) return
  form.observations ||= v.observations[0] ?? ''
  form.static ||= v.static[0] ?? ''
  form.source ||= v.sources[0] ?? ''
}, { immediate: true })

const nameProblem = computed(() => {
  const n = form.name.trim()
  if (!n) return null
  if (RESERVED_DATASET_NAMES.includes(n)) return `"${n}" is used by a page of this section. Choose another name.`
  return DATASET_NAME_PATTERN.test(n) ? null : 'Use letters, digits and . _ : - only, starting with a letter or digit.'
})
const taken = computed(() => !!o.value && [...o.value.arrivals, ...o.value.frames].includes(form.name.trim()))

async function onSubmit() {
  if (nameProblem.value) return
  // Empty fields are left out, so the server answers "field required".
  const c: Record<string, unknown> = { overwrite: form.overwrite }
  for (const k of ['observations', 'static', 'source', 'name'] as const) if (form[k].trim()) c[k] = form[k].trim()
  await submit(c)
}
</script>

<template>
  <form class="bf" novalidate @submit.prevent="onSubmit">
    <p class="bf__lede">Works out, for every observed trip, when it reached each stop of the schedule. The result is registered as an arrivals dataset.</p>
    <UFormField :ui="FIELD_UI" label="Observations" name="observations" required :error="err('observations')" help="Registered recorded positions.">
      <USelect v-if="o?.observations.length" v-model="form.observations" size="sm" :items="o.observations" class="w-full" />
      <UInput v-else v-model="form.observations" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
    </UFormField>
    <UFormField :ui="FIELD_UI" label="Schedule" name="static" required :error="err('static')" help="Registered static GTFS dataset.">
      <USelect v-if="o?.static.length" v-model="form.static" size="sm" :items="o.static" class="w-full" />
      <UInput v-else v-model="form.static" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
    </UFormField>
    <UFormField :ui="FIELD_UI" label="Source" name="source" required :error="err('source')">
      <USelect v-if="o?.sources.length" v-model="form.source" size="sm" :items="o.sources" class="w-full" />
      <UInput v-else v-model="form.source" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
    </UFormField>
    <UFormField :ui="FIELD_UI" label="Name" name="name" required :error="nameProblem ?? err('name')" help="The arrivals dataset to register. Written under the server's data folder.">
      <UInput v-model="form.name" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
    </UFormField>
    <label class="bf__check">
      <input v-model="form.overwrite" type="checkbox" class="bf__box">
      <span>Replace the file if it exists<template v-if="taken"> (a dataset named {{ form.name.trim() }} is registered)</template></span>
    </label>
    <p v-if="err('overwrite')" class="bf__bad" role="alert">{{ err('overwrite') }}</p>
    <DataJobStarted :job="started" :errors="errors" />
    <div class="bf__actions">
      <ShellReadOnly v-if="isViewer" what="Building arrivals" />
      <UButton v-else type="submit" label="Build arrivals" icon="i-lucide-play" size="sm" :loading="busy" :disabled="!!nameProblem" />
    </div>
  </form>
</template>

<style scoped>
.bf { display: flex; flex-direction: column; gap: 14px; padding: 12px; }
.bf__lede { font-size: 11px; line-height: 1.65; color: var(--color-main); }
.bf__check { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--color-main); cursor: pointer; }
.bf__box { accent-color: var(--color-accent); }
.bf__bad { font-size: 11px; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; }
.bf__actions { display: flex; justify-content: flex-end; padding-top: 6px; border-top: 1px solid var(--color-hair); }
</style>
