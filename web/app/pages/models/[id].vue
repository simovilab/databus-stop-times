<script setup lang="ts">
// The model card: what a model is, what it was trained on, and how it scored at
// each prediction horizon. Promote lives here, for operators.
import type { HorizonScoreOut } from '~/types/api'

const route = useRoute()
const id = computed(() => String(route.params.id))
useHead({ title: () => `${id.value} – models – stoptimes studio` })

const { data: model, error, status, refresh } = useModelDetail(id)
const { data: curve } = useModelCurve(id)
const { data: list } = useModelList()
const { data: pinList } = usePinList()
const { isViewer } = useSession()

const s = computed(() => model.value?.summary ?? null)
const registry = computed(() => model.value?.registry ?? list.value?.registry ?? null)
const notFound = computed(() => error.value?.statusCode === 404)
const firstLoad = computed(() => !model.value && status.value === 'pending')

const scores = computed<HorizonScoreOut[]>(() =>
  [...(model.value?.scores_by_horizon ?? [])].sort((a, b) => a.horizon_min_s - b.horizon_min_s)
)
const totalN = computed(() => scores.value.reduce((n, x) => n + x.n, 0))
const best = computed(() => (scores.value.length ? Math.min(...scores.value.map((x) => x.mae_s)) : null))

const data = computed(() => model.value?.data ?? {})
const prov = computed(() => model.value?.provenance ?? {})
const num = (v: unknown) => (typeof v === 'number' ? v.toLocaleString() : '—')
const windowText = computed(() => {
  const a = typeof data.value.start === 'string' ? fmtDay(data.value.start) : null
  const b = typeof data.value.end === 'string' ? fmtDay(data.value.end) : null
  return a || b ? `${a ?? '…'} – ${b ?? '…'}` : '—'
})
function fmtDay(iso: string): string {
  const t = Date.parse(iso)
  return Number.isNaN(t) ? iso : new Date(t).toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric', timeZone: 'UTC' })
}

const PARAMS_SHOWN = 8
const allParams = ref(false)
const params = computed(() => Object.entries(model.value?.params ?? {}))
const paramsShown = computed(() => (allParams.value ? params.value : params.value.slice(0, PARAMS_SHOWN)))

const KNOWN_PROV = new Set(['created_at', 'git_sha', 'seed', 'lib_versions'])
const provRows = computed(() => Object.entries(prov.value).filter(([k]) => !KNOWN_PROV.has(k)))
const libs = computed(() => Object.entries((prov.value.lib_versions as Record<string, string | null> | undefined) ?? {}))
const KNOWN_DATA = new Set(['start', 'end', 'n_samples', 'n_train', 'n_test'])
const dataRows = computed(() => Object.entries(data.value).filter(([k]) => !KNOWN_DATA.has(k)))
const metricRows = computed(() => Object.entries(model.value?.metrics ?? {}).filter(([k]) => k !== 'test_mae_seconds'))

const canPromote = computed(() => registry.value?.can_promote === true)
const promoteOpen = ref(false)
</script>

<template>
  <div class="mc">
    <NuxtLink to="/models" class="mc__back"><UIcon name="i-lucide-arrow-left" class="size-3" aria-hidden="true" /> Registry</NuxtLink>

    <UAlert v-if="notFound" color="neutral" variant="subtle" title="This model is not in the registry." :description="`No artifact with the id ${id}. It may have been removed, or the registry re-scanned since the link was made.`" class="mt-3" />
    <UAlert v-else-if="error && !model" color="error" variant="subtle" title="Could not load this model." :description="error.message" class="mt-3">
      <template #actions><UButton label="Try again" size="xs" variant="outline" @click="() => refresh()" /></template>
    </UAlert>

    <!-- Loading: the same boxes as the card, empty. -->
    <div v-else-if="firstLoad" aria-busy="true" aria-label="Loading model">
      <div class="mc__head"><span class="skel h-5 w-80 max-w-full" /></div>
      <div class="mc__facts"><div v-for="i in 6" :key="i" class="mc__fact"><span class="skel w-16" /><span class="skel h-4 w-24 mt-2" /></div></div>
      <div class="panel mt-3" style="height: 300px" />
    </div>

    <template v-else-if="model && s">
      <header class="mc__head">
        <div class="min-w-0">
          <h1 class="mc__title">{{ s.artifact_id }}</h1>
          <p class="mc__sub">
            <span class="text-main">{{ s.family }}</span><span aria-hidden="true">·</span>
            <span>{{ scopeLabel(s) }}</span><span aria-hidden="true">·</span>
            <span>predicts {{ model.target }}</span><span aria-hidden="true">·</span>
            <span>{{ model.format }}</span>
            <template v-if="s.source_id"><span aria-hidden="true">·</span><span>{{ s.source_id }}</span></template>
          </p>
          <div v-if="s.pinned_as.length" class="mt-2"><ModelsPinChips :pins="s.pinned_as" /></div>
        </div>
        <div class="mc__act">
          <template v-if="canPromote">
            <ShellReadOnly v-if="isViewer" what="Promoting a model" />
            <UButton v-else label="Promote" icon="i-lucide-arrow-up-right" size="xs" @click="promoteOpen = true" />
          </template>
        </div>
      </header>

      <dl class="mc__facts">
        <div class="mc__fact mc__fact--lead">
          <dt class="tile-l">Test MAE</dt>
          <dd class="tile-v">{{ s.metric === null ? '—' : s.metric.toFixed(1) }}<small v-if="s.metric !== null"> s</small></dd>
        </div>
        <div class="mc__fact"><dt class="tile-l">Data window</dt><dd class="mc__fv">{{ windowText }}</dd></div>
        <div class="mc__fact">
          <dt class="tile-l">Samples</dt>
          <dd class="mc__fv">{{ num(data.n_train) }} <span class="text-dim">train</span> · {{ num(data.n_test) }} <span class="text-dim">test</span></dd>
        </div>
        <div class="mc__fact"><dt class="tile-l">Created</dt><dd class="mc__fv"><time :datetime="s.created" :title="fmtStamp(s.created)">{{ fmtStamp(s.created) }}</time></dd></div>
        <div class="mc__fact"><dt class="tile-l">Git sha</dt><dd class="mc__fv" :title="typeof prov.git_sha === 'string' ? prov.git_sha : undefined">{{ shortSha(prov.git_sha) }}</dd></div>
        <div class="mc__fact"><dt class="tile-l">Seed</dt><dd class="mc__fv">{{ fmtValue(prov.seed) }}</dd></div>
      </dl>

      <p v-if="registry && !registry.can_promote" class="mc__note">
        Promote is not available on this registry{{ registry.reason ? `: ${registry.reason}` : '.' }}
      </p>

      <div class="mc__grid">
        <div class="mc__main">
          <AnalyticsChartCard title="Scores by horizon" :meta="totalN ? `${totalN.toLocaleString()} test predictions` : undefined" :empty="!scores.length" empty-text="This model was saved without per-horizon scores." :height="200">
            <template v-if="scores.length && best !== null" #lede>
              Error by how far ahead the prediction was made. Lowest: <b>{{ best.toFixed(1) }} s</b>.
            </template>
            <div class="mc__chart">
              <LazyModelsHorizonChart :scores="scores" :height="180" />
            </div>
            <div class="overflow-x-auto mt-4">
              <table class="rtable">
                <caption class="sr-only">Scores by horizon, in seconds</caption>
                <thead>
                  <tr>
                    <th scope="col">Horizon</th>
                    <th scope="col" class="num">MAE</th>
                    <th scope="col" class="num">RMSE</th>
                    <th scope="col" class="num">Median</th>
                    <th scope="col" class="num">Predictions</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="h in scores" :key="h.horizon_min_s">
                    <th scope="row" class="mc__rowh">{{ horizonLabel(h) }}</th>
                    <td class="num text-bright">{{ h.mae_s.toFixed(1) }}</td>
                    <td class="num">{{ h.rmse_s === null ? '—' : h.rmse_s.toFixed(1) }}</td>
                    <td class="num">{{ h.median_ae_s === null ? '—' : h.median_ae_s.toFixed(1) }}</td>
                    <td class="num text-dim">{{ h.n.toLocaleString() }}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </AnalyticsChartCard>

          <JobsTrainingCurve v-if="curve" :curve="curve" :height="240" />

          <section class="panel" aria-labelledby="mc-card">
            <div class="panel-header"><h2 id="mc-card" class="micro-label">Model card</h2><span class="text-[10px] text-dim">card.md</span></div>
            <div class="p-3">
              <ModelsCardMarkdown v-if="model.card" :source="model.card" />
              <p v-else class="text-[11px] text-dim">This model has no card. The facts on this page come from its metadata.</p>
            </div>
          </section>
        </div>

        <aside class="mc__side">
          <section class="panel" aria-labelledby="mc-feat">
            <div class="panel-header"><h2 id="mc-feat" class="micro-label">Features</h2><span class="text-[10px] text-dim">{{ model.features.length }}</span></div>
            <div class="p-3">
              <ul v-if="model.features.length" class="mc__feats">
                <li v-for="f in model.features" :key="f">{{ f }}</li>
              </ul>
              <p v-else class="text-[11px] text-dim">None listed: the model saw every column except the target.</p>
            </div>
          </section>

          <section class="panel" aria-labelledby="mc-params">
            <div class="panel-header"><h2 id="mc-params" class="micro-label">Params</h2><span class="text-[10px] text-dim">{{ params.length }}</span></div>
            <div class="px-3 py-2">
              <div v-for="[k, v] in paramsShown" :key="k" class="kv-row"><span class="k mc__k">{{ k }}</span><span class="v mc__v" :title="fmtValue(v)">{{ fmtValue(v) }}</span></div>
              <p v-if="!params.length" class="text-[11px] text-dim py-1">No parameters recorded.</p>
              <button v-if="params.length > PARAMS_SHOWN" type="button" class="mc__more" :aria-expanded="allParams" @click="allParams = !allParams">
                {{ allParams ? 'Show fewer' : `Show all ${params.length}` }}
              </button>
            </div>
          </section>

          <section class="panel" aria-labelledby="mc-data">
            <div class="panel-header"><h2 id="mc-data" class="micro-label">Data and provenance</h2></div>
            <div class="px-3 py-2">
              <div v-for="[k, v] in dataRows" :key="`d-${k}`" class="kv-row"><span class="k mc__k">{{ k.replace(/_/g, ' ') }}</span><span class="v mc__v" :title="fmtValue(v)">{{ fmtValue(v) }}</span></div>
              <div class="kv-row"><span class="k mc__k">samples</span><span class="v mc__v">{{ num(data.n_samples) }}</span></div>
              <div v-for="[k, v] in metricRows" :key="`m-${k}`" class="kv-row"><span class="k mc__k">{{ k.replace(/_/g, ' ') }}</span><span class="v mc__v">{{ v === null ? '—' : Number(v).toFixed(3).replace(/\.?0+$/, '') }}</span></div>
              <div v-for="[k, v] in provRows" :key="`p-${k}`" class="kv-row"><span class="k mc__k">{{ k.replace(/_/g, ' ') }}</span><span class="v mc__v" :title="fmtValue(v)">{{ fmtValue(v) }}</span></div>
              <div v-for="[k, v] in libs" :key="`l-${k}`" class="kv-row"><span class="k mc__k">{{ k }}</span><span class="v mc__v">{{ v ?? '—' }}</span></div>
              <div v-if="model.tags.length" class="kv-row"><span class="k mc__k">tags</span><span class="v mc__v">{{ model.tags.join(', ') }}</span></div>
              <div class="kv-row"><span class="k mc__k">location</span><span class="v mc__v" :title="model.location">{{ model.location }}</span></div>
            </div>
          </section>
        </aside>
      </div>

      <USlideover
        v-if="canPromote && !isViewer"
        v-model:open="promoteOpen"
        title="Promote model"
        description="Points a pin at this model. The agency profile records the change, so it can be rolled back."
      >
        <template #body>
          <LazyModelsPromoteForm
            v-if="promoteOpen"
            :artifact-id="s.artifact_id"
            :sources="pinList?.sources ?? []"
            :pins="pinList?.pins ?? []"
            :default-source="s.source_id"
            @close="promoteOpen = false"
          />
        </template>
      </USlideover>
    </template>
  </div>
</template>

<style scoped>
.mc { padding: 12px 12px 48px; }
.mc__back { display: inline-flex; align-items: center; gap: 6px; font-size: 11px; color: var(--color-dim); }
.mc__back:hover { color: var(--color-main); }
.mc__head { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 10px 16px; margin: 12px 0 14px; min-height: 28px; }
.mc__title { font-size: 17px; font-weight: 600; color: var(--color-bright); letter-spacing: 0.01em; overflow-wrap: anywhere; }
.mc__sub { display: flex; flex-wrap: wrap; gap: 2px 8px; margin-top: 4px; font-size: 11px; color: var(--color-dim); }
.mc__act { flex: none; }
.mc__facts {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 1px; background: var(--color-line); border: 1px solid var(--color-line);
}
.mc__fact { background: var(--color-panel); padding: 9px 12px; min-width: 0; display: flex; flex-direction: column; gap: 4px; min-height: 58px; }
.mc__fact--lead { box-shadow: inset 2px 0 0 var(--s-m1); }
.mc__fv { font-size: 12px; color: var(--color-main); font-variant-numeric: tabular-nums; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mc__note { margin-top: 10px; font-size: 11px; color: var(--color-dim); }
.mc__grid { display: grid; gap: 12px; margin-top: 12px; grid-template-columns: minmax(0, 1fr); }
@media (min-width: 1100px) { .mc__grid { grid-template-columns: minmax(0, 1fr) 340px; align-items: start; } }
.mc__main, .mc__side { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
.mc__chart { min-height: 238px; padding-top: 6px; }
.rtable .mc__rowh {
  text-align: left; font-weight: 400; color: var(--color-main); white-space: nowrap;
  text-transform: none; letter-spacing: normal; font-size: 11px; padding: 7px 10px;
  border-bottom: 1px solid var(--color-hair); background: transparent; position: static;
}
.rtable tbody tr:last-child .mc__rowh { border-bottom: none; }
.mc__feats { display: flex; flex-wrap: wrap; gap: 4px; list-style: none; margin: 0; padding: 0; }
.mc__feats li { padding: 1px 6px; font-size: 10.5px; color: var(--color-main); border: 1px solid var(--color-line); background: var(--color-raise); }
.mc__k { flex: none; text-transform: none !important; letter-spacing: 0.02em !important; }
.mc__v { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; text-align: right; }
.mc__more { margin-top: 6px; font-size: 11px; color: var(--color-accent); }
.mc__more:hover { text-decoration: underline; text-underline-offset: 3px; }
</style>
