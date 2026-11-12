<script setup lang="ts">
// Saved experiments: open, check the plan, run, delete.
import type { ExperimentSummary } from '~/types/api'

useHead({ title: 'train – stoptimes studio' })

const router = useRouter()
const now = useNow(60_000)
const { isViewer } = useSession()
const { data, error, status, refresh } = useExperimentList()
const { data: options } = useTrainOptions()

const experiments = computed<ExperimentSummary[]>(() => data.value?.experiments ?? [])
const firstLoad = computed(() => !data.value && status.value === 'pending')
const blockedReason = computed(() => {
  const o = options.value
  if (!o) return null
  if (!o.available) return o.reason ?? 'Training is not installed on this server.'
  return o.can_run ? null : (o.registry.reason ?? 'Runs are not available on this server.')
})

const reloading = ref(false)
async function onReload() {
  reloading.value = true
  await refresh()
  reloading.value = false
}

const toRun = ref<string | null>(null)
const toDelete = ref<string | null>(null)
const runOpen = computed({ get: () => toRun.value !== null, set: (v: boolean) => { if (!v) toRun.value = null } })
const deleteOpen = computed({ get: () => toDelete.value !== null, set: (v: boolean) => { if (!v) toDelete.value = null } })

const dataLabel = (e: ExperimentSummary) => [...e.sources, ...e.datasets].join(', ') || '—'
const href = (name: string) => `/train/${encodeURIComponent(name)}`
</script>

<template>
  <div class="tx">
    <div class="tx__head">
      <h1 class="sec-h flex-1 !my-0">Experiments</h1>
      <UButton label="Refresh" icon="i-lucide-refresh-cw" size="xs" color="neutral" variant="outline" :loading="reloading" @click="onReload" />
      <ShellReadOnly v-if="isViewer" what="Creating experiments" />
      <UButton v-else label="New experiment" icon="i-lucide-plus" size="xs" to="/train/new" />
    </div>

    <p v-if="blockedReason" class="tx__reason">Runs are not available here: {{ blockedReason }}</p>

    <UAlert v-if="error && !data" color="error" variant="subtle" title="Could not read the saved experiments." :description="error.message" class="mb-3">
      <template #actions><UButton label="Try again" size="xs" variant="outline" @click="onReload" /></template>
    </UAlert>

    <div v-if="firstLoad" class="panel" aria-busy="true" aria-label="Loading experiments">
      <table class="rtable"><tbody>
        <tr v-for="i in 5" :key="i"><td colspan="6"><span class="skel" :style="{ width: `${40 + ((i * 17) % 45)}%` }" /></td></tr>
      </tbody></table>
    </div>

    <div v-else-if="experiments.length" class="panel overflow-x-auto">
      <table class="rtable" aria-label="Experiments">
        <thead>
          <tr>
            <th scope="col">Name</th>
            <th scope="col" class="hidden sm:table-cell">Family</th>
            <th scope="col" class="hidden lg:table-cell">Target</th>
            <th scope="col" class="hidden md:table-cell">Data</th>
            <th scope="col" class="num hidden md:table-cell">Features</th>
            <th scope="col" class="hidden lg:table-cell">Split</th>
            <th scope="col" class="hidden sm:table-cell">Modified</th>
            <th scope="col"><span class="sr-only">Actions</span></th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="e in experiments" :key="e.name" :class="{ 'tx__bad': !e.valid, 'cursor-pointer': e.valid }" @click="e.valid && router.push(href(e.name))">
            <td class="tx__name">
              <NuxtLink :to="href(e.name)" class="tx__link" @click.stop>{{ e.name }}</NuxtLink>
              <p v-if="!e.valid" class="tx__problem">{{ e.problem ?? 'This file no longer loads.' }}</p>
            </td>
            <template v-if="e.valid">
              <td class="hidden sm:table-cell text-main">{{ e.family ?? '—' }}</td>
              <td class="hidden lg:table-cell text-dim">{{ e.target ?? '—' }}</td>
              <td class="hidden md:table-cell text-dim tx__data" :title="dataLabel(e)">{{ dataLabel(e) }}</td>
              <td class="num hidden md:table-cell">{{ e.n_features }}</td>
              <td class="hidden lg:table-cell text-dim">{{ splitLabel(e.split_kind) }}</td>
            </template>
            <td v-else colspan="5" class="hidden sm:table-cell" />
            <td class="hidden sm:table-cell text-dim whitespace-nowrap">
              <time :datetime="e.modified_at" :title="fmtStamp(e.modified_at)">{{ fmtAgo(e.modified_at, now) }}</time>
            </td>
            <td class="tx__acts" @click.stop>
              <UButton v-if="e.valid" icon="i-lucide-list-checks" size="xs" color="neutral" variant="ghost" :aria-label="`Check the plan for ${e.name}`" :to="`${href(e.name)}?plan=1`" />
              <template v-if="!isViewer">
                <UButton v-if="e.valid" icon="i-lucide-play" size="xs" color="neutral" variant="ghost" :aria-label="`Run ${e.name}`"
                  :disabled="!!blockedReason" :title="blockedReason ?? undefined" @click="toRun = e.name" />
                <UButton icon="i-lucide-trash-2" size="xs" color="neutral" variant="ghost" :aria-label="`Delete ${e.name}`" @click="toDelete = e.name" />
              </template>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-else-if="data" class="tx__empty">
      <p class="text-bright">No saved experiments yet.</p>
      <p class="mt-2 max-w-[60ch]">
        An experiment says which data to use, which model to train, with which features, and how to split it.
        Saved experiments are the same files <code>stoptimes train run</code> takes.
      </p>
      <UButton v-if="!isViewer" label="New experiment" icon="i-lucide-plus" size="xs" to="/train/new" class="mt-4" />
    </div>

    <USlideover v-if="!isViewer" v-model:open="runOpen" title="Run experiment" description="Trains a model on the Studio server as a job.">
      <template #body>
        <LazyTrainRunForm v-if="toRun" :name="toRun" :options="options" @created="(j) => router.push(`/jobs/${j.id}`)" @close="toRun = null" />
      </template>
    </USlideover>
    <USlideover v-if="!isViewer" v-model:open="deleteOpen" title="Delete experiment" description="Removes the saved file. This cannot be undone.">
      <template #body>
        <LazyTrainDeleteForm v-if="toDelete" :name="toDelete" @deleted="toDelete = null" @close="toDelete = null" />
      </template>
    </USlideover>
  </div>
</template>

<style scoped>
.tx { padding: 12px; }
.tx__head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; margin-bottom: 12px; }
.tx__reason { margin-bottom: 12px; font-size: 11px; color: var(--color-main); border-left: 2px solid var(--color-warn); padding: 2px 10px; }
.tx__name { max-width: 0; width: 34%; }
.tx__link { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--color-bright); }
.tx__link:hover { color: var(--color-accent); }
.tx__bad .tx__link { color: var(--color-dim); }
.tx__problem { margin-top: 2px; font-size: 10px; color: var(--color-dim); white-space: normal; overflow-wrap: anywhere; }
.tx__data { max-width: 16rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tx__acts { white-space: nowrap; text-align: right; }
.tx__empty { padding: 48px 4px; font-size: 12px; line-height: 1.7; color: var(--color-dim); }
</style>
