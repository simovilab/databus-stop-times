<script setup lang="ts">
// Recorder: per-recorder status from the status files, and the compact job.

useHead({ title: 'recorder – data – stoptimes studio' })

const now = useNow(15_000)
const { isViewer } = useSession()
const { data, error, status, refresh } = useRecorderList()
const cards = ref<{ refresh: () => Promise<void> }[]>([])

const recorders = computed(() => data.value?.recorders ?? [])
const firstLoad = computed(() => !data.value && status.value === 'pending')

const reloading = ref(false)
async function reload() {
  reloading.value = true
  await refresh()
  await Promise.all(cards.value.map((c) => c.refresh()))
  reloading.value = false
}
useVisibleInterval(() => reload(), 15_000, { immediate: false })
</script>

<template>
  <div class="rec">
    <div class="rec__head">
      <h1 class="sec-h flex-1 !my-0">Recorder</h1>
      <UButton label="Refresh" icon="i-lucide-refresh-cw" size="xs" color="neutral" variant="outline" :loading="reloading" @click="reload" />
    </div>

    <UAlert v-if="error && !data" color="error" variant="subtle" title="Could not read the recorders." :description="error.message" class="mb-3">
      <template #actions><UButton label="Try again" size="xs" variant="outline" @click="reload" /></template>
    </UAlert>

    <div class="rec__grid">
      <div class="rec__col">
        <div v-if="firstLoad" class="panel p-3" aria-busy="true" aria-label="Loading recorders"><span class="skel w-48" /></div>
        <DataRecorderCard v-for="r in recorders" :key="r.name" ref="cards" :summary="r" :now="now" />
        <div v-if="data && !recorders.length" class="rec__empty">
          <p class="text-bright">No recorder is configured.</p>
          <p class="mt-2 max-w-[60ch]">
            A recorder writes a status file as it polls a feed. None was found in <code>{{ data.status_dir }}</code>,
            and no agency file names a source to record.
          </p>
        </div>
        <p v-if="data && recorders.length" class="rec__dir">Status files in <code>{{ data.status_dir }}</code>. Refreshes every 15 seconds while this tab is open.</p>
      </div>

      <section class="panel rec__compact" aria-labelledby="rec-c">
        <div class="panel-header"><h2 id="rec-c" class="micro-label">Compact</h2><span class="rec__kind">record.compact</span></div>
        <div v-if="isViewer" class="p-3"><ShellReadOnly what="Compacting recordings" /></div>
        <LazyDataCompactForm v-else />
      </section>
    </div>
  </div>
</template>

<style scoped>
.rec { padding: 12px; }
.rec__head { display: flex; align-items: center; gap: 8px 12px; margin-bottom: 12px; }
.rec__grid { display: grid; gap: 12px; grid-template-columns: minmax(0, 1fr); align-items: start; }
@media (min-width: 1024px) { .rec__grid { grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr); } }
.rec__col { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
.rec__empty { padding: 32px 4px; font-size: 12px; line-height: 1.7; color: var(--color-dim); }
.rec__empty code, .rec__dir code { color: var(--color-main); overflow-wrap: anywhere; }
.rec__dir { font-size: 10px; color: var(--color-dim); overflow-wrap: anywhere; }
.rec__kind { font-size: 10px; color: var(--color-dim); }
</style>
