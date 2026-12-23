<script setup lang="ts">
// The headline of the most recent finished validation run: who predicted best,
// by how much, against the agency's own feed when the run has it.
import type { PerPredictorMetric, RunInfo, RunMetrics } from '~/types/api'

const props = defineProps<{ run: RunInfo }>()
const api = useApi()

const { data: metrics, error } = useAsyncData<RunMetrics | null>(
  () => `metrics:${props.run.id}`,
  () => api.getMetrics(props.run.id),
  { default: () => null }
)

const ranked = computed<PerPredictorMetric[]>(() =>
  [...(metrics.value?.per_predictor ?? [])].filter((p) => Number.isFinite(p.mae)).sort((a, b) => rankingMae(a) - rankingMae(b))
)
const best = computed(() => ranked.value[0] ?? null)
const incumbent = computed(() => ranked.value.find((p) => isIncumbent(p.predictor_id)) ?? null)
const gain = computed(() => {
  if (!best.value || !incumbent.value || best.value === incumbent.value || rankingMae(incumbent.value) === 0) return null
  return (1 - rankingMae(best.value) / rankingMae(incumbent.value)) * 100
})
const colors = computed(() => buildColorMap(ranked.value.map((p) => p.predictor_id)))
const maxMae = computed(() => Math.max(...ranked.value.map(rankingMae), 1))
const ended = computed(() => toDate(props.run.ended_at ?? props.run.started_at))
</script>

<template>
  <section class="panel lr" aria-labelledby="lr-h">
    <div class="panel-header">
      <h2 id="lr-h" class="micro-label">Latest validation result</h2>
      <NuxtLink :to="`/validate/runs/${run.id}`" class="lr__link">Open run</NuxtLink>
    </div>
    <div class="p-3">
      <p v-if="error" class="text-[11px] text-dim">Could not load this run's metrics: {{ error.message }}</p>
      <p v-else-if="!metrics" class="text-[11px] text-dim">Loading…</p>
      <p v-else-if="!best" class="text-[11px] text-dim">This run finished without scored predictions.</p>
      <template v-else>
        <p class="lr__lede">
          <b>{{ predictorLabel(best.predictor_id) }}</b> was closest, off by <b>{{ rankingMae(best).toFixed(1) }} s</b> on average over
          {{ (best.common_mae != null ? best.common_count! : best.count).toLocaleString() }} predictions<template v-if="best.common_mae != null"> every predictor made</template><template v-if="gain !== null">,
            {{ Math.abs(gain).toFixed(0) }}% {{ gain >= 0 ? 'better' : 'worse' }} than the agency feed ({{ rankingMae(incumbent!).toFixed(1) }} s)</template>.
        </p>
        <div class="lr__row lr__head" aria-hidden="true">
          <span /><span /><span class="lr__v">like-for-like</span><span class="lr__v">all</span><span class="lr__v">coverage</span>
        </div>
        <ol class="lr__rank">
          <li v-for="p in ranked.slice(0, 5)" :key="p.predictor_id" class="lr__row">
            <span class="lr__name" :class="{ best: p === best }" :title="p.predictor_id">{{ predictorLabel(p.predictor_id) }}</span>
            <span class="mbar lr__bar" aria-hidden="true">
              <span :style="{ width: `${(rankingMae(p) / maxMae) * 100}%`, background: colors[p.predictor_id] }" />
            </span>
            <span class="lr__v" :aria-label="`like-for-like ${p.common_mae?.toFixed(1) ?? 'none'}`">{{ p.common_mae != null ? `${p.common_mae.toFixed(1)} s` : '—' }}</span>
            <span class="lr__v lr__dim" :aria-label="`overall ${p.mae.toFixed(1)}`">{{ p.mae.toFixed(1) }} s</span>
            <span class="lr__v lr__dim" :aria-label="`coverage ${fmtCoverage(p.coverage)}`">{{ fmtCoverage(p.coverage) }}</span>
          </li>
        </ol>
        <p class="lr__foot">{{ likeForLikeNote(ranked) }}</p>
        <p class="lr__foot lr__meta">
          {{ run.params.source }} · {{ run.params.predictors.length }} predictors ·
          finished {{ ended ? ended.toLocaleString() : '—' }}
        </p>
      </template>
    </div>
  </section>
</template>

<style scoped>
.lr__link { font-size: 11px; color: var(--color-accent); }
.lr__link:hover { text-decoration: underline; text-underline-offset: 3px; }
.lr__lede { font-size: 13px; line-height: 1.65; color: var(--color-main); max-width: 60ch; text-wrap: pretty; }
.lr__lede b { color: var(--color-bright); font-weight: 600; }
.lr__head { margin-top: 12px; font-size: 10px; color: var(--color-dim); }
.lr__dim { color: var(--color-dim); }
.lr__meta { margin-top: 4px; }
.lr__rank { list-style: none; margin: 0; padding: 0; }
.lr__row { display: grid; grid-template-columns: minmax(90px, 26%) 1fr 70px 52px 52px; align-items: center; gap: 10px; padding: 3px 0; font-size: 11px; }
.lr__name { color: var(--color-dim); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.lr__name.best { color: var(--color-bright); }
.lr__v { text-align: right; color: var(--color-main); font-variant-numeric: tabular-nums; }
.lr__foot { margin-top: 12px; font-size: 10px; color: var(--color-dim); }
</style>
