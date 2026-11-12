<script setup lang="ts">
// Sources: every registered dataset. Open one for its coverage and diagnosis; register or remove.
import type { DatasetSummary } from '~/types/api'

useHead({ title: 'data – stoptimes studio' })

const router = useRouter()
const now = useNow(60_000)
const { isViewer } = useSession()
const { data, error, status, refresh } = useDatasetList()

const datasets = computed<DatasetSummary[]>(() => data.value?.datasets ?? [])
const firstLoad = computed(() => !data.value && status.value === 'pending')

const reloading = ref(false)
async function onReload() {
  reloading.value = true
  await refreshDatasets()
  reloading.value = false
}

const registerOpen = ref(false)
const toRemove = ref<string | null>(null)
const removeOpen = computed({ get: () => toRemove.value !== null, set: (v: boolean) => { if (!v) toRemove.value = null } })
const justAdded = ref<string | null>(null)

function onRegistered(name: string) {
  registerOpen.value = false
  justAdded.value = name
}
</script>

<template>
  <div class="ds">
    <div class="ds__head">
      <h1 class="sec-h flex-1 !my-0">Sources</h1>
      <UButton label="Refresh" icon="i-lucide-refresh-cw" size="xs" color="neutral" variant="outline" :loading="reloading" @click="onReload" />
      <ShellReadOnly v-if="isViewer" what="Registering a dataset" />
      <UButton v-else label="Register" icon="i-lucide-plus" size="xs" @click="registerOpen = true" />
    </div>

    <p v-if="justAdded" class="ds__ok" role="status">
      <UIcon name="i-lucide-check" class="size-3.5 text-ok" aria-hidden="true" />
      <span>Registered <NuxtLink :to="datasetHref(justAdded)" class="text-accent hover:underline">{{ justAdded }}</NuxtLink>.</span>
    </p>

    <UAlert v-if="error && !data" color="error" variant="subtle" title="Could not read the data catalog." :description="error.message" class="mb-3">
      <template #actions><UButton label="Try again" size="xs" variant="outline" @click="onReload" /></template>
    </UAlert>

    <div v-if="firstLoad" class="panel" aria-busy="true" aria-label="Loading datasets">
      <table class="rtable"><tbody>
        <tr v-for="i in 5" :key="i"><td colspan="6"><span class="skel" :style="{ width: `${40 + ((i * 17) % 45)}%` }" /></td></tr>
      </tbody></table>
    </div>

    <div v-else-if="datasets.length" class="panel overflow-x-auto">
      <table class="rtable" aria-label="Data sources">
        <thead>
          <tr>
            <th scope="col">Name</th>
            <th scope="col">Kind</th>
            <th scope="col" class="hidden md:table-cell">Format</th>
            <th scope="col" class="hidden sm:table-cell">Dates</th>
            <th scope="col" class="num hidden sm:table-cell">Rows</th>
            <th scope="col" class="hidden lg:table-cell">Location</th>
            <th scope="col" class="hidden xl:table-cell">Added</th>
            <th scope="col"><span class="sr-only">Actions</span></th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="d in datasets" :key="d.name" class="cursor-pointer" @click="router.push(datasetHref(d.name))">
            <td class="ds__name">
              <NuxtLink :to="datasetHref(d.name)" class="ds__link" @click.stop>{{ d.name }}</NuxtLink>
              <p v-if="d.source_id" class="ds__sub">{{ d.source_id }}</p>
            </td>
            <td class="text-main whitespace-nowrap">{{ d.kind }}<span v-if="d.observation_kind" class="text-dim"> · {{ d.observation_kind.replace('_', ' ') }}</span></td>
            <td class="hidden md:table-cell text-dim">{{ formatLabel(d) }}</td>
            <td class="hidden sm:table-cell text-dim whitespace-nowrap">{{ dateRange(d) }}</td>
            <td class="num hidden sm:table-cell">{{ fmtInt(d.row_count) }}</td>
            <td class="hidden lg:table-cell text-dim ds__loc" :title="d.location">{{ d.location }}</td>
            <td class="hidden xl:table-cell text-dim whitespace-nowrap">
              <time :datetime="d.added_at" :title="fmtStamp(d.added_at)">{{ fmtAgo(d.added_at, now) }}</time>
            </td>
            <td class="ds__acts" @click.stop>
              <UButton v-if="!isViewer" icon="i-lucide-trash-2" size="xs" color="neutral" variant="ghost" :aria-label="`Remove ${d.name} from the catalog`" @click="toRemove = d.name" />
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-else-if="data" class="ds__empty">
      <p class="text-bright">No datasets are registered yet.</p>
      <p class="mt-2 max-w-[60ch]">
        A dataset is a name for data on disk or in the object store: recorded positions, a GTFS schedule, built arrivals or a training frame.
        Registered names are what replays and experiments refer to. Same as <code>stoptimes data add</code>.
      </p>
      <UButton v-if="!isViewer" label="Register a dataset" icon="i-lucide-plus" size="xs" class="mt-4" @click="registerOpen = true" />
    </div>

    <USlideover v-if="!isViewer" v-model:open="registerOpen" title="Register a dataset" description="Adds an entry to the data catalog. The data stays where it is.">
      <template #body>
        <LazyDataRegisterForm v-if="registerOpen" @registered="onRegistered" @close="registerOpen = false" />
      </template>
    </USlideover>
    <USlideover v-if="!isViewer" v-model:open="removeOpen" title="Remove from the catalog" description="Forgets the name. The files are not deleted.">
      <template #body>
        <LazyDataRemoveForm v-if="toRemove" :dataset="datasets.find((d) => d.name === toRemove) ?? null" :name="toRemove" @removed="toRemove = null" @close="toRemove = null" />
      </template>
    </USlideover>
  </div>
</template>

<style scoped>
.ds { padding: 12px; }
.ds__head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; margin-bottom: 12px; }
.ds__ok { display: flex; gap: 8px; align-items: center; margin-bottom: 12px; font-size: 11px; color: var(--color-main); border-left: 2px solid var(--color-ok); padding: 2px 10px; }
.ds__name { max-width: 0; width: 28%; min-width: 7rem; }
.ds__link { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--color-bright); }
.ds__link:hover { color: var(--color-accent); }
.ds__sub { margin-top: 2px; font-size: 10px; color: var(--color-dim); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ds__loc { max-width: 18rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ds__acts { white-space: nowrap; text-align: right; }
.ds__empty { padding: 48px 4px; font-size: 12px; line-height: 1.7; color: var(--color-dim); }
.ds__empty code { color: var(--color-main); }
</style>
