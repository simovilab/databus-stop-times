<script setup lang="ts">
// TrainingCurve – train and validation loss against boosting round.
// Live (a running job) the line grows from the left towards the round cap; finished (a job
// or a model) it spans the rounds actually fitted. Drawn from the vccs primitives like
// GapLineChart, so axes, grid, tooltip and palette tokens are the app's own.
import { CartesianGrid, LineChart, Line, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'vccs'
import type { TrainingCurve } from '~/types/api'
import type { RateSample } from '~/utils/curve'

const props = withDefaults(defineProps<{
  curve: TrainingCurve | null
  /** The job is queued or running: a missing or short curve means "not yet", not "never". */
  live?: boolean
  /** The job has not started (queued). */
  waiting?: boolean
  /** The job's current stage while no round has arrived (data loading, feature building). */
  stage?: string | null
  height?: number
  title?: string
}>(), { live: false, waiting: false, stage: null, height: 260, title: 'Training curve' })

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
const xEnd = computed(() => {
  const n = sum.value?.round ?? 1
  return running.value && cap.value ? Math.max(cap.value, n) : Math.max(n, 2)
})
const xDomain = computed<[number, number]>(() => [1, xEnd.value])
const xTicks = computed(() => niceTicks(xEnd.value).map((t) => Math.max(1, t)).filter((t, i, a) => a.indexOf(t) === i))
const yDomain = computed<[string, string]>(() => ['auto', 'auto'])
const yDecimals = computed(() => {
  const vs = rows.value.flatMap((r) => [r.train, r.val]).filter((v): v is number => v !== null)
  return vs.length ? tickDecimals(Math.min(...vs), Math.max(...vs)) : 0
})

const f = fmtLoss
const n0 = (v: number) => v.toLocaleString('en-US')

// The sentence under the title. It always holds a line or two, so the chart does not jump when
// the fit ends and the wording changes.
const lede = computed(() => {
  const c = props.curve
  const s = sum.value
  if (!c || !s) return undefined
  if (running.value) {
    return hasVal.value
      ? `Fitting${cap.value ? `, up to ${n0(cap.value)} rounds` : ''}. The validation loss is the one to watch; it stops the fit when it stops improving.`
      : `Fitting${cap.value ? `, ${n0(cap.value)} rounds` : ''} with no held-out days, so only the training loss is shown.`
  }
  if (!hasVal.value) return `${n0(s.round)} rounds fitted with no held-out days; the loss shown is on the training rows.`
  if (c.stopped_early) return `Stopped early at round ${n0(s.round)}: validation ${metric.value} stopped improving after round ${n0(s.bestRound ?? 0)}, at ${f(s.best)} ${unit.value}.`
  return `All ${n0(s.round)} rounds fitted; best validation ${metric.value} ${f(s.best)} ${unit.value} at round ${n0(s.bestRound ?? 0)}.`
})

const summaryLabel = computed(() => {
  const s = sum.value
  if (!s) return 'Training curve, no data yet'
  return `Training ${metric.value} by boosting round. Round ${s.round}${cap.value ? ` of ${cap.value}` : ''}: train ${f(s.train)} ${unit.value}`
    + (hasVal.value ? `, validation ${f(s.val)} ${unit.value}` : '')
    + (s.best !== null ? `. Best validation ${f(s.best)} ${unit.value} at round ${s.bestRound}` : '')
    + (props.curve?.complete ? (props.curve.stopped_early ? '. Stopped early.' : '. All rounds fitted.') : '. Still training.')
})

// A polite announcement that changes on phase changes only (waiting, fitting, done), never per round.
const announce = computed(() => {
  if (props.curve?.complete) return lede.value ?? 'Training finished.'
  if (running.value && sum.value) return 'Training in progress.'
  return ''
})

const emptyText = computed(() => {
  if (props.waiting) return 'Waiting for the job to start. The curve appears with the first boosting round.'
  if (props.live) return props.stage ? `Preparing the data (${props.stage}). The curve appears with the first boosting round.` : 'Preparing the data. The curve appears with the first boosting round.'
  return 'This run reported no training curve. Only gradient-boosted models report one, and runs made before curves were kept have none.'
})

// Speed and time left, from when each round arrived in this browser. A reload starts a fresh
// window, so the numbers appear a couple of seconds after the page opens.
const samples = ref<RateSample[]>([])
watch(() => sum.value?.round ?? 0, (round) => {
  if (!round || !running.value) return
  const now = Date.now()
  samples.value = [...samples.value.filter((p) => now - p.t <= 8000), { t: now, round }]
})
const rate = computed(() => (running.value ? roundsPerSecond(samples.value) : null))
const left = computed(() => {
  const n = sum.value?.round
  return rate.value && cap.value && n && n < cap.value ? (cap.value - n) / rate.value : null
})

interface Stat { key: string; label: string; value: string; note?: string }
const stats = computed<Stat[]>(() => {
  const s = sum.value
  if (!s) return []
  const u = unit.value
  const out: Stat[] = [{ key: 'round', label: 'Round', value: n0(s.round), note: cap.value ? `of ${n0(cap.value)}` : undefined }]
  out.push({ key: 'train', label: 'Train', value: f(s.train), note: u })
  if (hasVal.value) {
    out.push({ key: 'val', label: 'Validation', value: f(s.val), note: u })
    out.push({ key: 'best', label: 'Best', value: f(s.best), note: s.bestRound !== null ? `${u}, round ${n0(s.bestRound)}` : u })
  }
  if (running.value) {
    out.push({ key: 'rate', label: 'Speed', value: rate.value ? rate.value.toFixed(rate.value >= 10 ? 0 : 1) : '—', note: 'rounds/s' })
    out.push({ key: 'left', label: 'Left', value: left.value !== null ? fmtEta(left.value) : '—', note: left.value !== null ? 'at most' : undefined })
  }
  return out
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
const fmtTickY = (v: number) => v.toLocaleString('en-US', { minimumFractionDigits: yDecimals.value, maximumFractionDigits: yDecimals.value })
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
    <template v-if="lede" #lede><span class="tc__lede">{{ lede }}</span></template>
    <template #actions>
      <span v-if="running" class="tc__live" role="status"><span class="tc__dot" aria-hidden="true" />training</span>
      <span v-else-if="curve?.complete && curve.stopped_early" class="tc__tag">stopped early</span>
    </template>

    <p class="sr-only" role="status" aria-live="polite">{{ announce }}</p>
    <dl v-if="stats.length" class="tc__stats">
      <div v-for="st in stats" :key="st.key" class="tc__stat">
        <dt>{{ st.label }}</dt>
        <dd><span class="tc__val">{{ st.value }}</span><span v-if="st.note" class="tc__note">{{ st.note }}</span></dd>
      </div>
    </dl>

    <div class="vue-chrts" role="group" :aria-label="summaryLabel">
      <ul class="flex flex-wrap justify-end gap-x-4 gap-y-1 mb-2 text-[11px]" aria-label="Series (click to hide)">
        <li v-for="s in series" :key="s.key">
          <button type="button" class="tc__series inline-flex items-center gap-1.5 transition-opacity" :class="hidden.has(s.key) ? 'opacity-35' : 'opacity-100'" :aria-pressed="!hidden.has(s.key)" @click="toggle(s.key)">
            <span class="inline-block w-3 h-[2px]" :style="{ background: s.color }" />
            <span class="text-main">{{ s.name }}</span>
          </button>
        </li>
        <li v-if="bestPoint" class="inline-flex items-center gap-1.5 text-dim">
          <span class="inline-block w-3 border-t border-dashed" style="border-color: var(--vc-reference-line-color)" />best round
        </li>
      </ul>
      <ResponsiveContainer width="100%" :height="height">
        <LineChart :data="rows" :margin="{ top: 8, right: 14, bottom: 4, left: 0 }">
          <CartesianGrid :vertical="false" stroke="var(--vc-grid-color)" stroke-dasharray="var(--vc-grid-dash)" />
          <XAxis
            data-key="round" type="number" :domain="xDomain" :allow-data-overflow="true"
            :tick="tickStyle" :tick-line="false" :axis-line="axisLine" :tick-margin="8" :ticks="xTicks" :height="44"
            :tick-formatter="(v: number) => n0(Math.round(v))"
            :label="{ value: 'boosting round', position: 'insideBottom', offset: 0, style: { fill: 'var(--vc-axis-label-color)', fontSize: 10 } }"
          />
          <YAxis
            type="number" :domain="yDomain" :tick="tickStyle" :tick-line="false" :axis-line="false" :tick-count="5"
            :tick-formatter="fmtTickY" :width="56"
            :label="{ value: `${metric} (${unit})`, angle: -90, position: 'insideLeft', style: { fill: 'var(--vc-axis-label-color)', fontSize: 10, textAnchor: 'middle' } }"
          />
          <ReferenceLine v-if="bestPoint && !(running && bestPoint.x === sum?.round)" :x="bestPoint.x" stroke="var(--vc-reference-line-color)" stroke-dasharray="3 3" />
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
          />
          <ReferenceDot
            v-if="bestPoint" :x="bestPoint.x" :y="bestPoint.y" :r="4.5" fill="var(--color-panel)" :stroke="VAL" :stroke-width="2"
          />
        </LineChart>
      </ResponsiveContainer>
    </div>

    <div class="tc__foot">
      <button type="button" class="tc__toggle" :aria-expanded="showTable" aria-controls="tc-table" @click="showTable = !showTable">
        {{ showTable ? 'Hide table' : 'Table view' }}
      </button>
      <span v-if="curve && curve.rounds.length < 3" class="text-dim">Only {{ curve.rounds.length }} round{{ curve.rounds.length === 1 ? '' : 's' }} so far.</span>
    </div>
    <div v-if="showTable" id="tc-table" class="overflow-x-auto mt-3">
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
.tc__lede { display: block; min-height: 2lh; }
.tc__stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); margin: 4px 0 10px; border-top: 1px solid var(--color-hair); border-left: 1px solid var(--color-hair); }
.tc__stat { padding: 6px 10px 7px; min-width: 0; border-right: 1px solid var(--color-hair); border-bottom: 1px solid var(--color-hair); }
.tc__stat dt { font-size: 9px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--color-dim); }
.tc__stat dd { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0 5px; margin-top: 2px; }
.tc__val { font-size: 14px; font-variant-numeric: tabular-nums; color: var(--color-bright); }
.tc__note { font-size: 10px; color: var(--color-dim); }
.tc__series:focus-visible, .tc__toggle:focus-visible { outline: 1px solid var(--color-accent); outline-offset: 2px; }
.tc__rowh { font-weight: 400; text-align: left; color: var(--color-main); }
@keyframes tc-pulse { 50% { opacity: 0.35; } }
@media (prefers-reduced-motion: reduce) { .tc__dot { animation: none; } }
</style>
