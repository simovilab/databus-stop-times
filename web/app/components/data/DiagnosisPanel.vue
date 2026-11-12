<script setup lang="ts">
// The latest diagnosis report, grouped by severity, and the button that makes a new one.
import type { DatasetDiagnosis, DatasetSummary } from '~/types/api'
import { ApiError } from '~/composables/useApi'
import { toFormErrors } from '~/utils/fieldErrors'

const props = defineProps<{ dataset: DatasetSummary; staticChoices: readonly string[] }>()
const api = useApi()
const { isViewer } = useSession()
const now = useNow(60_000)

const key = computed(() => `diagnosis:${props.dataset.name}`)
const { data, error, status, refresh } = useAsyncData<DatasetDiagnosis | null>(
  () => key.value, () => api.getDiagnosis(props.dataset.name), { default: () => null, watch: [() => props.dataset.name] }
)
const report = computed(() => data.value?.report ?? null)

const staticName = ref('')
const plan = computed(() => diagnoseConfig(props.dataset, staticName.value))
const busy = ref(false)
const started = ref<string | null>(null)
const problem = ref<string | null>(null)

async function run() {
  if (!('config' in plan.value) || busy.value) return
  busy.value = true
  problem.value = null
  try {
    const job = await api.createJob({ kind: 'data.diagnose', label: null, config: plan.value.config })
    started.value = job.id
  } catch (e) {
    if (e instanceof ApiError && e.status === 422) {
      const f = toFormErrors(e.detail, ['dataset', 'trip_updates', 'static'])
      problem.value = [...f.general, ...Object.values(f.fields).flat()].join('; ')
    } else problem.value = e instanceof ApiError ? e.message : 'Could not start the diagnosis.'
  } finally {
    busy.value = false
  }
}

const groups = computed(() => report.value?.groups ?? [])
const samplesOf = (f: { samples?: string[] }): string[] => f.samples ?? []
const verdict = computed(() => (report.value ? SEVERITY_META[report.value.verdict_severity] : null))
// The CLI's sentence starts with the severity word, which the label already shows.
const verdictText = computed(() => (report.value?.verdict ?? '').replace(/^[A-Z]+\s+[—-]\s+/, ''))
const windowLabel = computed(() => {
  const w = report.value?.window ?? {}
  return w.from || w.to ? `${w.from ?? '…'} to ${w.to ?? '…'}` : 'whole dataset'
})
</script>

<template>
  <section class="panel" aria-labelledby="dg-h">
    <div class="panel-header">
      <h2 id="dg-h" class="micro-label">Diagnosis</h2>
      <UButton label="Reload" icon="i-lucide-refresh-cw" size="xs" color="neutral" variant="ghost" :loading="status === 'pending'" @click="() => refresh()" />
    </div>

    <div class="dg__bar">
      <ShellReadOnly v-if="isViewer" what="Running a diagnosis" />
      <template v-else>
        <label v-if="dataset.kind === 'observations' && staticChoices.length" class="dg__static">
          <span class="field-label !mb-1">Check against schedule</span>
          <USelect v-model="staticName" size="sm" :items="[{ label: 'None', value: '' }, ...staticChoices.map((s) => ({ label: s, value: s }))]" class="w-full" />
        </label>
        <UButton :label="report ? 'Run diagnosis again' : 'Run diagnosis'" icon="i-lucide-stethoscope" size="xs" :loading="busy" :disabled="!('config' in plan)" @click="run" />
      </template>
      <p v-if="'reason' in plan" class="dg__note">{{ plan.reason }}</p>
    </div>
    <p v-if="started" class="dg__started" role="status">
      <UIcon name="i-lucide-check" class="size-3.5 text-ok" aria-hidden="true" />
      <span>Started. <NuxtLink :to="`/jobs/${started}`" class="text-accent hover:underline">Follow the job</NuxtLink>, then reload this report.</span>
    </p>
    <p v-if="problem" class="dg__bad" role="alert">{{ problem }}</p>

    <UAlert v-if="error && !data" color="error" variant="subtle" title="Could not read the diagnosis." :description="error.message" class="m-3" />
    <div v-else-if="!data" class="p-3" aria-busy="true"><span class="skel w-64" /></div>

    <div v-else-if="!report" class="dg__none">
      <p class="text-bright">No diagnosis yet.</p>
      <p class="mt-1">A diagnosis checks timestamps, positions, gaps and schedule matches, and says what each problem blocks.</p>
    </div>

    <div v-else>
      <div v-if="verdict" class="dg__verdict" :class="`tone-${verdict.tone}`">
        <UIcon :name="verdict.icon" class="size-4 flex-none" aria-hidden="true" />
        <div class="min-w-0">
          <p class="dg__verdict-t"><span class="dg__sev">{{ verdict.label }}</span> {{ verdictText }}</p>
          <p class="dg__meta">
            <time :datetime="report.generated_at" :title="fmtStamp(report.generated_at)">{{ fmtAgo(report.generated_at, now) }}</time>
            · window {{ windowLabel }} · {{ fmtInt(report.vp_rows) }} position rows · {{ fmtInt(report.tu_rows) }} trip-update rows ·
            <NuxtLink :to="`/jobs/${report.job_id}`" class="hover:underline">job {{ shortJobId(report.job_id) }}</NuxtLink>
          </p>
        </div>
      </div>

      <p v-if="!groups.length" class="dg__none">The report holds no findings.</p>
      <section v-for="g in groups" :key="g.severity" class="dg__group" :aria-label="`${SEVERITY_META[g.severity].label} findings`">
        <h3 class="dg__gh" :class="`tone-${SEVERITY_META[g.severity].tone}`">
          <UIcon :name="SEVERITY_META[g.severity].icon" class="size-3.5" aria-hidden="true" />
          {{ SEVERITY_META[g.severity].label }} <span class="dg__count">{{ g.findings.length }}</span>
        </h3>
        <ul class="dg__list">
          <li v-for="f in g.findings" :key="f.id" class="dg__f" :class="`tone-${SEVERITY_META[g.severity].tone}`">
            <p class="dg__ft">{{ f.title }}
              <span v-if="f.count" class="dg__fc">{{ f.count.toLocaleString() }}<template v-if="f.total != null"> of {{ f.total.toLocaleString() }}</template><template v-if="f.share != null"> ({{ fmtShare(f.share) }})</template></span>
            </p>
            <p class="dg__fx">{{ f.explanation }}</p>
            <p v-if="f.blocks" class="dg__fx"><span class="dg__k">Blocks</span> {{ f.blocks }}</p>
            <p v-if="f.recommendation" class="dg__fx"><span class="dg__k">Do</span> {{ f.recommendation }}</p>
            <details v-if="samplesOf(f).length" class="dg__det">
              <summary>{{ samplesOf(f).length }} sample{{ samplesOf(f).length === 1 ? '' : 's' }}</summary>
              <pre>{{ samplesOf(f).join('\n') }}</pre>
            </details>
          </li>
        </ul>
      </section>
    </div>
  </section>
</template>

<style scoped>
.dg__bar { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 8px 16px; padding: 10px; border-bottom: 1px solid var(--color-hair); }
.dg__static { min-width: 12rem; flex: 0 1 18rem; }
.dg__note { font-size: 11px; color: var(--color-dim); max-width: 60ch; }
.dg__started { display: flex; gap: 8px; align-items: center; padding: 8px 10px; font-size: 11px; color: var(--color-main); }
.dg__bad { margin: 8px 10px; font-size: 11px; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; }
.dg__none { padding: 20px 12px; font-size: 12px; line-height: 1.65; color: var(--color-dim); }
.dg__verdict { display: flex; gap: 10px; align-items: flex-start; padding: 10px 12px; border-bottom: 1px solid var(--color-line); border-left: 2px solid var(--color-dim); background: var(--color-raise); }
.dg__verdict-t { font-size: 12px; line-height: 1.6; color: var(--color-bright); }
.dg__sev { text-transform: uppercase; letter-spacing: 0.1em; font-size: 10px; margin-right: 6px; }
.dg__meta { margin-top: 2px; font-size: 10px; color: var(--color-dim); overflow-wrap: anywhere; }
.tone-err { --tone: var(--color-err); }
.tone-warn { --tone: var(--color-warn); }
.tone-idle { --tone: var(--color-dim); }
.dg__verdict { border-left-color: var(--tone, var(--color-dim)); }
.dg__verdict > :first-child { color: var(--tone, var(--color-dim)); }
.dg__gh { display: flex; align-items: center; gap: 6px; padding: 8px 12px 4px; font-size: 10px; letter-spacing: 0.14em; text-transform: uppercase; color: var(--tone, var(--color-dim)); font-weight: 400; }
.dg__count { color: var(--color-dim); letter-spacing: 0; }
.dg__list { list-style: none; margin: 0; padding: 0 12px 8px; }
.dg__f { padding: 8px 0 8px 10px; margin-top: 6px; border-left: 2px solid var(--tone, var(--color-dim)); }
.dg__ft { font-size: 12px; color: var(--color-bright); }
.dg__fc { margin-left: 8px; font-size: 10px; color: var(--color-dim); font-variant-numeric: tabular-nums; }
.dg__fx { margin-top: 3px; font-size: 11px; line-height: 1.6; color: var(--color-main); overflow-wrap: anywhere; }
.dg__k { font-size: 9px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--color-dim); margin-right: 6px; }
.dg__det { margin-top: 4px; font-size: 10px; color: var(--color-dim); }
.dg__det summary { cursor: pointer; }
.dg__det summary:hover { color: var(--color-main); }
.dg__det pre { margin: 4px 0 0; padding: 6px 8px; max-height: 200px; overflow: auto; background: var(--color-void); border: 1px solid var(--color-hair); color: var(--color-main); font-size: 10.5px; line-height: 1.55; }
</style>
