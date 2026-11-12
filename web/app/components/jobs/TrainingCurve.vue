<script setup lang="ts">
// TrainingCurve – train and validation loss against boosting round.
// Live (a running job) the line grows from the left towards the round cap; finished (a job
// or a model) it spans the rounds actually fitted. Drawn from the vccs primitives like
// GapLineChart, so axes, grid, tooltip and palette tokens are the app's own.
import { CartesianGrid, LineChart, Line, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'vccs'
import type { TrainingCurve } from '~/types/api'

const props = withDefaults(defineProps<{
  curve: TrainingCurve | null
  /** The job is queued or running: a missing or short curve means "not yet", not "never". */
  live?: boolean
  /** The job has not started (queued). */
  waiting?: boolean
  height?: number
  title?: string
}>(), { live: false, waiting: false, height: 260, title: 'Training curve' })

const TRAIN = 'var(--s-m2)'
const VAL = 'var(--s-m1)'

const all = computed(() => (props.curve ? curveRows(props.curve) : []))
const rows = computed(() => thinRows(all.value, props.curve?.best_round ?? null))
const sum = computed(() => (props.curve ? summarizeCurve(props.curve) : null))
const hasVal = computed(() => !!props.curve?.val)
const cap = computed(() => props.curve?.n_estimators ?? null)
const running = computed(() => props.live && !props.curve?.complete)
const unit = computed(() => (props.curve?.unit === 'seconds' ? 's' : (props.curve?.unit ?? '')))
const metric = computed(() => (props.curve?.metric ?? 'mae').toUpperCase())

// Live, the x axis runs to the round cap so the curve visibly fills the available rounds.
const xDomain = computed<[number, number]>(() => {
  const n = sum.value?.round ?? 1
  const end = running.value && cap.value ? Math.max(cap.value, n) : Math.max(n, 2)
  return [1, end]
})
const yDomain = computed<[string, string]>(() => ['auto', 'auto'])

const f = (v: number | null | undefined) => (v === null || v === undefined ? '—' : v.toFixed(1))

const lede = computed(() => {
  const c = props.curve
  const s = sum.value
  if (!c || !s) return undefined
  const roundText = cap.value ? `${s.round.toLocaleString()} of ${cap.value.toLocaleString()}` : s.round.toLocaleString()
  if (running.value) return `Round ${roundText}. ${hasVal.value ? `Validation ${f(s.val)} ${unit.value}` : `Train ${f(s.train)} ${unit.value}`}${s.best !== null ? `, best ${f(s.best)} at round ${s.bestRound}` : ''}.`
  if (!hasVal.value) return `${s.round.toLocaleString()} rounds fitted with no held-out days; the loss shown is on the training rows.`
  if (c.stopped_early) return `Stopped early at round ${s.round.toLocaleString()}: validation ${metric.value} stopped improving after round ${s.bestRound}, at ${f(s.best)} ${unit.value}.`
  return `All ${s.round.toLocaleString()} rounds fitted; best validation ${metric.value} ${f(s.best)} ${unit.value} at round ${s.bestRound}.`
})

const summaryLabel = computed(() => {
  const s = sum.value
  if (!s) return 'Training curve, no data yet'
  return `Training ${metric.value} by boosting round. Round ${s.round}${cap.value ? ` of ${cap.value}` : ''}: train ${f(s.train)} ${unit.value}`
    + (hasVal.value ? `, validation ${f(s.val)} ${unit.value}` : '')
    + (s.best !== null ? `. Best validation ${f(s.best)} ${unit.value} at round ${s.bestRound}` : '')
    + (props.curve?.complete ? (props.curve.stopped_early ? '. Stopped early.' : '. All rounds fitted.') : '. Still training.')
})

const emptyText = computed(() => {
  if (props.waiting) return 'Waiting for the job to start. The curve appears with the first boosting round.'
  if (props.live) return 'Waiting for the first boosting round.'
  return 'This run reported no training curve. Only gradient-boosted models report one, and runs made before curves were kept have none.'
})

const hidden = ref<Set<string>>(new Set())
function toggle(key: string) {
  const next = new Set(hidden.value)
  if (next.has(key)) next.delete(key)
  else next.add(key)
  hidden.value = next
}
const series = computed(() => [
  { key: 'train', name: 'Train', color: TRAIN },
  ...(hasVal.value ? [{ key: 'val', name: 'Validation', color: VAL }] : [])
])

const tickStyle = { fill: 'var(--vc-tick-color)', fontSize: 10 }
const axisLine = { stroke: 'var(--vc-axis-line-color)' }
const dots = computed(() => rows.value.length <= 40)

const last = computed(() => rows.value[rows.value.length - 1] ?? null)
const bestPoint = computed(() => {
  const s = sum.value
  if (!s || s.best === null || s.bestRound === null) return null
  return { x: s.bestRound, y: s.best }
})

interface TipEntry { payload?: { round: number; train: number | null; val: number | null } }
const showTable = ref(false)
const table = computed(() => tableRows(all.value, props.curve?.best_round ?? null))
</script>

<template>
  <AnalyticsChartCard :title="title" :meta="curve ? `${metric}, ${curve.unit}` : undefined" :empty="!curve || !curve.rounds.length" :empty-text="emptyText" :height="height">
    <template v-if="lede" #lede>{{ lede }}</template>
    <template #actions>
      <span v-if="running" class="tc__live" role="status"><span class="tc__dot" aria-hidden="true" />training</span>
      <span v-else-if="curve?.complete && curve.stopped_early" class="tc__tag">stopped early</span>
    </template>

    <div class="vue-chrts" role="group" :aria-label="summaryLabel">
      <ul class="flex flex-wrap justify-end gap-x-4 gap-y-1 mb-2 text-[11px]" aria-label="Series (click to hide)">
        <li v-for="s in series" :key="s.key">
          <button type="button" class="inline-flex items-center gap-1.5 transition-opacity" :class="hidden.has(s.key) ? 'opacity-35' : 'opacity-100'" :aria-pressed="!hidden.has(s.key)" @click="toggle(s.key)">
            <span class="inline-block w-3 h-[2px]" :style="{ background: s.color }" />
            <span class="text-main">{{ s.name }}</span>
          </button>
        </li>
        <li v-if="bestPoint" class="inline-flex items-center gap-1.5 text-dim">
          <span class="inline-block w-3 border-t border-dashed" style="border-color: var(--vc-reference-line-color)" />best round
        </li>
      </ul>
      <ResponsiveContainer width="100%" :height="height">
        <LineChart :data="rows" :margin="{ top: 8, right: 64, bottom: 4, left: 0 }">
          <CartesianGrid :vertical="false" stroke="var(--vc-grid-color)" stroke-dasharray="var(--vc-grid-dash)" />
          <XAxis
            data-key="round" type="number" :domain="xDomain" :allow-data-overflow="true"
            :tick="tickStyle" :tick-line="false" :axis-line="axisLine" :tick-margin="8" :tick-count="6" :height="44"
            :tick-formatter="(v: number) => String(Math.round(v))"
            :label="{ value: 'boosting round', position: 'insideBottom', offset: 0, style: { fill: 'var(--vc-axis-label-color)', fontSize: 10 } }"
          />
          <YAxis
            type="number" :domain="yDomain" :tick="tickStyle" :tick-line="false" :axis-line="false" :tick-count="5"
            :tick-formatter="(v: number) => `${Math.round(v)}`" :width="56"
            :label="{ value: `${metric} (${unit})`, angle: -90, position: 'insideLeft', style: { fill: 'var(--vc-axis-label-color)', fontSize: 10, textAnchor: 'middle' } }"
          />
          <ReferenceLine v-if="bestPoint" :x="bestPoint.x" stroke="var(--vc-reference-line-color)" stroke-dasharray="3 3" />
          <Tooltip :cursor="{ stroke: 'var(--vc-axis-line-color)', strokeWidth: 1 }" :is-animation-active="false">
            <template #content="{ payload, active }">
              <div v-if="active && (payload as TipEntry[])?.[0]?.payload" class="ctip">
                <div class="ctip__title">Round {{ (payload as TipEntry[])[0]!.payload!.round.toLocaleString() }}<template v-if="bestPoint && (payload as TipEntry[])[0]!.payload!.round === bestPoint.x"> · best</template></div>
                <div v-for="s in series.filter((x) => !hidden.has(x.key))" :key="s.key" class="ctip__row">
                  <span class="sw" :style="{ background: s.color }" />
                  <span class="n">{{ s.name }}</span>
                  <span class="v">{{ f((payload as TipEntry[])[0]!.payload![s.key as 'train' | 'val']) }} {{ unit }}</span>
                </div>
              </div>
            </template>
          </Tooltip>
          <Line
            v-for="s in series" :key="s.key" :data-key="s.key" :name="s.name" type="monotone"
            :stroke="s.color" :stroke-width="2" :hide="hidden.has(s.key)" :connect-nulls="true"
            :dot="dots ? { r: 2.5, fill: 'var(--color-panel)', stroke: s.color, strokeWidth: 1.5 } : false"
            :active-dot="{ r: 4, fill: s.color, stroke: 'var(--color-panel)', strokeWidth: 2 }"
            :is-animation-active="false"
          />
          <ReferenceDot
            v-for="s in series.filter((x) => !hidden.has(x.key) && last && last[x.key as 'train' | 'val'] !== null)"
            :key="`end-${s.key}`" :x="last!.round" :y="last![s.key as 'train' | 'val'] as number" :r="3" :fill="s.color" stroke="none"
            :label="{ value: s.name, position: 'right', fill: s.color, fontSize: 10 }"
          />
          <ReferenceDot
            v-if="bestPoint" :x="bestPoint.x" :y="bestPoint.y" :r="4.5" fill="var(--color-panel)" :stroke="VAL" :stroke-width="2"
            :label="{ value: `best ${bestPoint.y.toFixed(1)}`, position: 'top', fill: 'var(--color-bright)', fontSize: 10 }"
          />
        </LineChart>
      </ResponsiveContainer>
    </div>

    <div class="tc__foot">
      <button type="button" class="tc__toggle" :aria-expanded="showTable" @click="showTable = !showTable">
        {{ showTable ? 'Hide table' : 'Table view' }}
      </button>
      <span v-if="curve && curve.rounds.length < 3" class="text-dim">Only {{ curve.rounds.length }} round{{ curve.rounds.length === 1 ? '' : 's' }} so far.</span>
    </div>
    <div v-if="showTable" class="overflow-x-auto mt-2">
      <table class="rtable">
        <caption class="sr-only">Training {{ metric }} by boosting round, in {{ curve?.unit }}</caption>
        <thead>
          <tr>
            <th scope="col">Round</th>
            <th scope="col" class="num">Train</th>
            <th v-if="hasVal" scope="col" class="num">Validation</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in table" :key="r.round">
            <th scope="row" class="tc__rowh">{{ r.round.toLocaleString() }}<span v-if="r.round === curve?.best_round" class="text-dim"> · best</span></th>
            <td class="num">{{ f(r.train) }}</td>
            <td v-if="hasVal" class="num text-bright">{{ f(r.val) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </AnalyticsChartCard>
</template>

<style scoped>
.tc__live { display: inline-flex; align-items: center; gap: 6px; font-size: 10px; color: var(--color-accent); letter-spacing: 0.04em; }
.tc__dot { width: 6px; height: 6px; background: var(--color-accent); animation: tc-pulse 1.6s ease-in-out infinite; }
.tc__tag { font-size: 10px; color: var(--color-warn, var(--color-main)); border: 1px solid var(--color-line); padding: 1px 6px; }
.tc__foot { display: flex; gap: 12px; align-items: center; margin-top: 6px; font-size: 10px; }
.tc__toggle { color: var(--color-dim); }
.tc__toggle:hover { color: var(--color-main); }
.tc__rowh { font-weight: 400; text-align: left; color: var(--color-main); }
@keyframes tc-pulse { 50% { opacity: 0.35; } }
@media (prefers-reduced-motion: reduce) { .tc__dot { animation: none; } }
</style>
