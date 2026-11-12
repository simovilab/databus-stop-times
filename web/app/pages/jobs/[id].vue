<script setup lang="ts">
import type { Job, TrainingCurve } from '~/types/api'
import { ApiError } from '~/composables/useApi'

const route = useRoute()
const id = computed(() => String(route.params.id))
const api = useApi()
const now = useNow(1000)

const { data: fetched, error: fetchError, refresh } = useAsyncData<Job | null>(
  () => `job:${id.value}`,
  () => api.getJob(id.value),
  { default: () => null }
)

// A train.run job draws its loss curve. The stream replays every point on each (re)connect;
// this first fetch only fills the chart before the socket is up.
const isTrain = computed(() => (fetched.value?.kind ?? stream.job.value?.kind) === 'train.run')
const { data: fetchedCurve } = useAsyncData<TrainingCurve | null>(
  () => `job-curve:${id.value}`,
  () => api.getJobCurve(id.value).then((r) => r.curve).catch(() => null),
  { default: () => null, watch: [id] }
)

const stream = useJobStream(id)
const curve = computed<TrainingCurve | null>(() => {
  const live = stream.curve.value
  const first = fetchedCurve.value
  return live && (!first || live.rounds.length >= first.rounds.length) ? live : first
})
onMounted(() => stream.start())
watch(id, () => {
  stream.reset()
  stream.start()
})

// The stream's state messages are newer than the fetch; prefer them.
const job = computed<Job | null>(() => stream.job.value ?? fetched.value)
const progress = computed(() => stream.progress.value ?? job.value?.progress ?? null)
const live = computed(() => !!job.value && !isTerminal(job.value.state))
const notFound = computed(() => fetchError.value instanceof ApiError && fetchError.value.status === 404)

useHead({ title: () => `job ${shortJobId(id.value)} – stoptimes studio` })

const FINAL_TEXT: Partial<Record<Job['state'], string>> = {
  succeeded: 'This job succeeded.',
  failed: 'This job failed.',
  cancelled: 'This job was cancelled.',
  lost: 'This job was lost: the API restarted while it was queued or running, so its outcome is unknown.'
}

function onCancelled(j: Job) {
  fetched.value = j
}
const { isViewer } = useSession()
</script>

<template>
  <div class="jd">
    <nav class="jd__crumb" aria-label="Breadcrumb">
      <NuxtLink to="/jobs" class="hover:text-main">Jobs</NuxtLink>
      <span aria-hidden="true">/</span>
      <span class="text-main">{{ shortJobId(id) }}</span>
    </nav>

    <div v-if="notFound || stream.missing.value" class="jd__msg">
      <p class="text-bright text-sm">There is no job {{ id }}.</p>
      <p class="mt-1">It may have been removed from this Studio home. <NuxtLink to="/jobs" class="text-accent hover:underline">See all jobs</NuxtLink></p>
    </div>
    <UAlert v-else-if="fetchError && !job" color="error" variant="subtle" :title="fetchError.message" class="m-3">
      <template #actions><UButton label="Try again" size="xs" variant="outline" @click="() => refresh()" /></template>
    </UAlert>

    <template v-else-if="job">
      <header class="jd__head">
        <div class="min-w-0">
          <div class="flex items-center gap-3 flex-wrap">
            <h1 class="jd__title">{{ job.label || JOB_KIND_LABEL[job.kind] }}</h1>
            <JobsStateBadge :state="job.state" size="md" />
          </div>
          <p class="jd__sub">
            <span>{{ job.kind }}</span><span aria-hidden="true">·</span><span>{{ job.id }}</span><span aria-hidden="true">·</span><span>by {{ job.started_by }}</span>
          </p>
        </div>
        <ShellReadOnly v-if="live && isViewer" what="Cancelling a job" />
        <JobsCancelControl v-else-if="live" :job-id="job.id" @cancelled="onCancelled" @gone="() => refresh()" />
      </header>

      <JobsTrainingCurve v-if="isTrain" :curve="curve" :live="live" :waiting="job.state === 'queued'" :stage="progress?.stage" class="jd__curve" />

      <div class="jd__grid">
        <div class="jd__side">
          <section class="panel p-3">
            <JobsTimeline :job="job" :now="now" />
            <JobsProgressBar v-if="progress && live" :progress="progress" class="mt-3" />
          </section>

          <section v-if="job.error" class="jd__error" role="alert">
            <div class="micro-label" style="color: var(--color-err)">Error</div>
            <pre>{{ job.error }}</pre>
          </section>

          <section v-if="job.result" class="panel">
            <div class="panel-header"><span class="micro-label">Result</span></div>
            <div class="px-3 py-1"><JobsResultView :result="job.result" :kind="job.kind" /></div>
          </section>

          <JobsCommandLine :argv="job.argv" />

          <section class="panel">
            <div class="panel-header"><span class="micro-label">Config</span></div>
            <div class="px-3 py-1"><JobsConfigList :config="job.config" /></div>
          </section>

          <p v-if="!live" class="jd__final">
            {{ FINAL_TEXT[job.state] }} A finished job is final; to run it again, start a new job with the same settings.
          </p>
        </div>

        <div class="jd__log">
          <LazyJobsLogPane :lines="stream.lines" :version="stream.logVersion.value" :live="live" />
        </div>
      </div>
    </template>

    <div v-else class="jd__msg">Loading job…</div>
  </div>
</template>

<style scoped>
.jd { padding: 10px 12px 16px; }
.jd__crumb { display: flex; gap: 8px; font-size: 11px; color: var(--color-dim); margin-bottom: 10px; }
.jd__head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 10px 16px; margin-bottom: 12px; }
.jd__title { font-size: 18px; color: var(--color-bright); font-weight: 600; overflow-wrap: anywhere; }
.jd__sub { display: flex; flex-wrap: wrap; gap: 4px 8px; margin-top: 3px; font-size: 11px; color: var(--color-dim); }
.jd__curve { margin-bottom: 12px; }
.jd__grid { display: grid; gap: 12px; grid-template-columns: minmax(0, 1fr); }
.jd__side { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
.jd__log { height: 70vh; min-height: 320px; min-width: 0; }
@media (min-width: 1024px) {
  .jd__grid { grid-template-columns: minmax(340px, 400px) minmax(0, 1fr); }
  .jd__log { height: calc(100vh - var(--shell-h) - 104px); position: sticky; top: calc(var(--shell-h) + 10px); }
}
.jd__error { border: 1px solid color-mix(in oklab, var(--color-err) 45%, var(--color-line)); background: color-mix(in oklab, var(--color-err) 6%, var(--color-panel)); padding: 8px 10px; }
.jd__error pre { margin-top: 4px; font-size: 11px; color: var(--color-bright); white-space: pre-wrap; overflow-wrap: anywhere; }
.jd__final { font-size: 11px; line-height: 1.6; color: var(--color-dim); }
.jd__msg { padding: 32px 4px; font-size: 12px; color: var(--color-dim); }
</style>
