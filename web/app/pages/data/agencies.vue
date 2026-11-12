<script setup lang="ts">
// Agencies: the files that say where an agency's feeds are. Create, edit, check a feed, delete.
import type { SourceDoc } from '~/types/api'

useHead({ title: 'agencies – data – stoptimes studio' })

const { isViewer } = useSession()
const { data: caps } = useCapabilities()
const { data, error, status } = useAgencies()

const rows = computed(() => data.value ?? [])
const firstLoad = computed(() => !data.value && status.value === 'pending')
const canEdit = computed(() => !isViewer.value && (caps.value?.sources?.can_edit ?? true))
const blockedReason = computed(() => (caps.value?.sources && !caps.value.sources.can_edit ? caps.value.sources.reason : null))

const reloading = ref(false)
async function onReload() {
  reloading.value = true
  await refreshAgencies()
  reloading.value = false
}

const formOpen = ref(false)
const editing = ref<SourceDoc | null>(null)
const toRemove = ref<string | null>(null)
const removeOpen = computed({ get: () => toRemove.value !== null, set: (v: boolean) => { if (!v) toRemove.value = null } })
const flash = ref<string | null>(null)

function openNew() { editing.value = null; formOpen.value = true }
function openEdit(doc: SourceDoc | null) { if (doc) { editing.value = doc; formOpen.value = true } }
function onSaved(name: string) { formOpen.value = false; flash.value = `Saved ${name}.` }
function onRemoved() { flash.value = `Deleted ${toRemove.value}.`; toRemove.value = null }

function feeds(row: { source: { gtfs_static_url: string; vehicle_positions_url: string; trip_updates_url: string } }): string {
  const s = row.source
  const have = [s.gtfs_static_url && 'static', s.vehicle_positions_url && 'positions', s.trip_updates_url && 'updates'].filter(Boolean)
  return have.length ? have.join(' · ') : 'none'
}
</script>

<template>
  <div class="ag">
    <div class="ag__head">
      <h1 class="sec-h flex-1 !my-0">Agencies</h1>
      <UButton label="Refresh" icon="i-lucide-refresh-cw" size="xs" color="neutral" variant="outline" :loading="reloading" @click="onReload" />
      <ShellReadOnly v-if="isViewer" what="Editing agencies" />
      <UButton v-else label="New agency" icon="i-lucide-plus" size="xs" :disabled="!canEdit" @click="openNew" />
    </div>

    <p v-if="blockedReason" class="ag__block" role="status">
      <UIcon name="i-lucide-lock" class="size-3.5 text-dim" aria-hidden="true" />
      <span>Agencies cannot be edited here: {{ blockedReason }}</span>
    </p>
    <p v-if="flash" class="ag__ok" role="status">
      <UIcon name="i-lucide-check" class="size-3.5 text-ok" aria-hidden="true" /><span>{{ flash }}</span>
    </p>

    <UAlert v-if="error && !data" color="error" variant="subtle" title="Could not read the agencies." :description="error.message" class="mb-3">
      <template #actions><UButton label="Try again" size="xs" variant="outline" @click="onReload" /></template>
    </UAlert>

    <div v-if="firstLoad" class="panel" aria-busy="true" aria-label="Loading agencies">
      <table class="rtable"><tbody>
        <tr v-for="i in 3" :key="i"><td colspan="4"><span class="skel" :style="{ width: `${40 + ((i * 17) % 45)}%` }" /></td></tr>
      </tbody></table>
    </div>

    <div v-else-if="rows.length" class="panel overflow-x-auto">
      <table class="rtable" aria-label="Agencies">
        <thead>
          <tr>
            <th scope="col">Name</th>
            <th scope="col" class="hidden sm:table-cell">Time zone</th>
            <th scope="col">Feeds</th>
            <th scope="col" class="num hidden md:table-cell">Poll</th>
            <th scope="col"><span class="sr-only">Actions</span></th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in rows" :key="r.source.name">
            <td class="ag__name">{{ r.source.name }}</td>
            <td class="hidden sm:table-cell text-dim">{{ r.doc?.config.timezone ?? '–' }}</td>
            <td class="text-main whitespace-nowrap">{{ feeds(r) }}</td>
            <td class="num hidden md:table-cell">{{ r.source.poll_interval_s }} s</td>
            <td class="ag__acts">
              <template v-if="canEdit">
                <UButton icon="i-lucide-pencil" size="xs" color="neutral" variant="ghost" :aria-label="`Edit ${r.source.name}`" :disabled="!r.doc" @click="openEdit(r.doc)" />
                <UButton icon="i-lucide-trash-2" size="xs" color="neutral" variant="ghost" :aria-label="`Delete ${r.source.name}`" @click="toRemove = r.source.name" />
              </template>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-else-if="data" class="ag__empty">
      <p class="text-bright">No agencies are configured.</p>
      <p class="mt-2 max-w-[60ch]">
        An agency file names an agency's static GTFS and GTFS-realtime feeds. Recorders, replays and registered datasets refer to it by name.
      </p>
      <UButton v-if="canEdit" label="New agency" icon="i-lucide-plus" size="xs" class="mt-4" @click="openNew" />
    </div>

    <USlideover v-if="canEdit" v-model:open="formOpen" :title="editing ? `Edit ${editing.name}` : 'New agency'" description="Writes the agency file in the sources directory.">
      <template #body>
        <LazyDataAgencyForm v-if="formOpen" :doc="editing" @saved="onSaved" @close="formOpen = false" />
      </template>
    </USlideover>
    <USlideover v-if="canEdit" v-model:open="removeOpen" title="Delete agency" description="Deletes the agency file.">
      <template #body>
        <LazyDataAgencyRemove v-if="toRemove" :name="toRemove" @removed="onRemoved" @close="toRemove = null" />
      </template>
    </USlideover>
  </div>
</template>

<style scoped>
.ag { padding: 12px; }
.ag__head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; margin-bottom: 12px; }
.ag__ok, .ag__block { display: flex; gap: 8px; align-items: center; margin-bottom: 12px; font-size: 11px; color: var(--color-main); border-left: 2px solid var(--color-ok); padding: 2px 10px; overflow-wrap: anywhere; }
.ag__block { border-left-color: var(--color-line); }
.ag__name { color: var(--color-bright); overflow-wrap: anywhere; }
.ag__acts { white-space: nowrap; text-align: right; }
.ag__empty { padding: 48px 4px; font-size: 12px; line-height: 1.7; color: var(--color-dim); }
</style>
