<script setup lang="ts">
// Training frame: the table a model trains on. Starts a `data.frame` job in one of two modes:
// from built arrivals, or live (arrivals come from the pings, split by day ranges).
import { DATASET_NAME_PATTERN, DAY_RANGE_PATTERN, RESERVED_DATASET_NAMES } from '~/types/api'

const FIELDS = ['observations', 'static', 'source', 'name', 'arrivals', 'max_stops_ahead', 'keep_unlabeled', 'overwrite', 'live', 'train_days', 'val_days', 'rows_per_day', 'seed', 'arrival_radius_m'] as const
const FIELD_UI = { label: 'field-label !mb-1', help: 'text-[10px] text-dim', error: 'text-[11px]' }
const { data: options } = useDataOptions()
const { isViewer } = useSession()
const { busy, started, errors, err, submit } = useStartJob('data.frame', FIELDS)

const form = reactive({
  observations: '', static: '', source: '', name: '',
  live: false, arrivals: '', max_stops_ahead: '5', keep_unlabeled: false,
  train_days: '', val_days: '', rows_per_day: '', seed: '42', arrival_radius_m: '',
  overwrite: false
})
const o = computed(() => options.value)
watch(o, (v) => {
  if (!v) return
  form.observations ||= v.observations[0] ?? ''
  form.static ||= v.static[0] ?? ''
  form.source ||= v.sources[0] ?? ''
  form.arrivals ||= v.arrivals[0] ?? ''
}, { immediate: true })

const MODES = [
  { value: false, label: 'From arrivals', hint: 'Labels each row with the arrival time found in a built arrivals dataset.' },
  { value: true, label: 'Live', hint: 'Takes arrivals from the pings themselves and splits train and validation by day ranges.' }
] as const

const nameProblem = computed(() => {
  const n = form.name.trim()
  if (!n) return null
  if (RESERVED_DATASET_NAMES.includes(n)) return `"${n}" is used by a page of this section. Choose another name.`
  return DATASET_NAME_PATTERN.test(n) ? null : 'Use letters, digits and . _ : - only, starting with a letter or digit.'
})
const daysProblem = (v: string): string | undefined => (v.trim() && !DAY_RANGE_PATTERN.test(v.trim()) ? 'Use START:END as YYYY-MM-DD:YYYY-MM-DD.' : undefined)

function intOrText(v: string): number | string {
  return /^-?\d+$/.test(v.trim()) ? Number(v.trim()) : v.trim()
}
function numOrText(v: string): number | string {
  return v.trim() !== '' && Number.isFinite(Number(v)) ? Number(v) : v.trim()
}

async function onSubmit() {
  if (nameProblem.value || daysProblem(form.train_days) || daysProblem(form.val_days)) return
  // Only the fields of the chosen mode are sent: the server refuses the other mode's.
  const c: Record<string, unknown> = { live: form.live, overwrite: form.overwrite }
  for (const k of ['observations', 'static', 'source', 'name'] as const) if (form[k].trim()) c[k] = form[k].trim()
  if (form.live) {
    if (form.train_days.trim()) c.train_days = form.train_days.trim()
    if (form.val_days.trim()) c.val_days = form.val_days.trim()
    if (form.rows_per_day.trim()) c.rows_per_day = intOrText(form.rows_per_day)
    if (form.arrival_radius_m.trim()) c.arrival_radius_m = numOrText(form.arrival_radius_m)
    if (form.seed.trim()) c.seed = intOrText(form.seed)
  } else {
    if (form.arrivals.trim()) c.arrivals = form.arrivals.trim()
    if (form.max_stops_ahead.trim()) c.max_stops_ahead = intOrText(form.max_stops_ahead)
    c.keep_unlabeled = form.keep_unlabeled
  }
  await submit(c)
}
</script>

<template>
  <form class="bf" novalidate @submit.prevent="onSubmit">
    <p class="bf__lede">Builds the table a model trains on and registers it as a training frame. Name it in an experiment's datasets.</p>

    <fieldset class="bf__modes">
      <legend class="field-label">Mode</legend>
      <label v-for="m in MODES" :key="String(m.value)" class="bf__mode" :class="{ on: form.live === m.value }">
        <input v-model="form.live" type="radio" name="frame-mode" :value="m.value" class="sr-only">
        <span class="bf__mode-n">{{ m.label }}</span>
        <span class="bf__mode-h">{{ m.hint }}</span>
      </label>
    </fieldset>
    <p v-if="err('live')" class="bf__bad" role="alert">{{ err('live') }}</p>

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

    <template v-if="!form.live">
      <UFormField :ui="FIELD_UI" label="Arrivals" name="arrivals" required :error="err('arrivals')" help="A built arrivals dataset.">
        <USelect v-if="o?.arrivals.length" v-model="form.arrivals" size="sm" :items="o.arrivals" class="w-full" />
        <UInput v-else v-model="form.arrivals" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
      </UFormField>
      <div class="bf__row">
        <UFormField :ui="FIELD_UI" label="Stops ahead" name="max_stops_ahead" :error="err('max_stops_ahead')" help="1 to 100">
          <UInput v-model="form.max_stops_ahead" size="sm" inputmode="numeric" class="w-full" />
        </UFormField>
      </div>
      <label class="bf__check">
        <input v-model="form.keep_unlabeled" type="checkbox" class="bf__box">
        <span>Keep rows without an arrival label</span>
      </label>
    </template>
    <template v-else>
      <div class="bf__row">
        <UFormField :ui="FIELD_UI" label="Train days" name="train_days" required :error="daysProblem(form.train_days) ?? err('train_days')" help="START:END, inclusive">
          <UInput v-model="form.train_days" size="sm" placeholder="2026-03-01:2026-03-21" autocomplete="off" spellcheck="false" class="w-full" />
        </UFormField>
        <UFormField :ui="FIELD_UI" label="Validation days" name="val_days" :error="daysProblem(form.val_days) ?? err('val_days')" help="Optional, START:END">
          <UInput v-model="form.val_days" size="sm" placeholder="2026-03-22:2026-03-28" autocomplete="off" spellcheck="false" class="w-full" />
        </UFormField>
      </div>
      <div class="bf__row">
        <UFormField :ui="FIELD_UI" label="Rows per day" name="rows_per_day" :error="err('rows_per_day')" help="Optional cap">
          <UInput v-model="form.rows_per_day" size="sm" inputmode="numeric" class="w-full" />
        </UFormField>
        <UFormField :ui="FIELD_UI" label="Arrival radius (m)" name="arrival_radius_m" :error="err('arrival_radius_m')" help="Live only. Default 30; 0 = crossing only.">
          <UInput v-model="form.arrival_radius_m" size="sm" inputmode="decimal" class="w-full" />
        </UFormField>
      </div>
      <UFormField :ui="FIELD_UI" label="Seed" name="seed" :error="err('seed')" help="Fixes sampling so a rerun gives the same rows.">
        <UInput v-model="form.seed" size="sm" inputmode="numeric" class="w-40" />
      </UFormField>
    </template>

    <UFormField :ui="FIELD_UI" label="Name" name="name" required :error="nameProblem ?? err('name')" help="The frame to register. Written under the server's data folder.">
      <UInput v-model="form.name" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
    </UFormField>
    <label class="bf__check">
      <input v-model="form.overwrite" type="checkbox" class="bf__box">
      <span>Replace the file if it exists</span>
    </label>
    <p v-if="err('overwrite') || err('keep_unlabeled')" class="bf__bad" role="alert">{{ err('overwrite') ?? err('keep_unlabeled') }}</p>

    <DataJobStarted :job="started" :errors="errors" />
    <div class="bf__actions">
      <ShellReadOnly v-if="isViewer" what="Building a training frame" />
      <UButton v-else type="submit" label="Build frame" icon="i-lucide-play" size="sm" :loading="busy" :disabled="!!nameProblem" />
    </div>
  </form>
</template>

<style scoped>
.bf { display: flex; flex-direction: column; gap: 14px; padding: 12px; }
.bf__lede { font-size: 11px; line-height: 1.65; color: var(--color-main); }
.bf__modes { display: grid; grid-template-columns: 1fr 1fr; gap: 1px; background: var(--color-line); border: 1px solid var(--color-line); min-width: 0; }
.bf__modes legend { padding: 0; margin-bottom: 6px; }
@media (max-width: 480px) { .bf__modes { grid-template-columns: 1fr; } }
.bf__mode { display: flex; flex-direction: column; gap: 3px; padding: 8px 10px; background: var(--color-panel); cursor: pointer; }
.bf__mode.on { background: var(--color-accent-wash); box-shadow: inset 2px 0 0 var(--color-accent); }
.bf__mode:has(input:focus-visible) { outline: 1px solid var(--color-accent); outline-offset: -1px; }
.bf__mode-n { font-size: 12px; color: var(--color-bright); }
.bf__mode-h { font-size: 10px; line-height: 1.5; color: var(--color-dim); }
.bf__mode.on .bf__mode-h { color: var(--color-main); }
.bf__row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
@media (max-width: 480px) { .bf__row { grid-template-columns: 1fr; } }
.bf__check { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--color-main); cursor: pointer; }
.bf__box { accent-color: var(--color-accent); }
.bf__bad { font-size: 11px; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; }
.bf__actions { display: flex; justify-content: flex-end; padding-top: 6px; border-top: 1px solid var(--color-hair); }
</style>
