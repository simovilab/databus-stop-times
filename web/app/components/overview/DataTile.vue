<script setup lang="ts">
// Overview: registered datasets and how fresh the recorders are.
const now = useNow(30_000)
const { data: list, error } = useDatasetList()
const { data: rec } = useRecorderList()

const kinds = computed(() => {
  const counts = new Map<string, number>()
  for (const d of list.value?.datasets ?? []) counts.set(d.kind, (counts.get(d.kind) ?? 0) + 1)
  return [...counts.entries()].map(([k, n]) => `${n} ${k}`).join(' · ')
})
const recorders = computed(() => rec.value?.recorders ?? [])
const health = computed(() => recorders.value.map((r) => ({ r, h: recorderHealth(r, now.value) })))
const freshest = computed(() => {
  const ages = recorders.value.map((r) => pollAgeSeconds(r, now.value)).filter((a): a is number => a !== null)
  return ages.length ? Math.min(...ages) : null
})
const live = computed(() => health.value.filter((x) => x.h === 'live').length)
const problems = computed(() => health.value.filter((x) => x.h === 'stale' || x.h === 'crashed'))
</script>

<template>
  <section class="panel" aria-labelledby="ov-data">
    <div class="panel-header">
      <h2 id="ov-data" class="micro-label">Data</h2>
      <NuxtLink to="/data" class="dt__more">Sources</NuxtLink>
    </div>
    <p v-if="error && !list" class="dt__empty">Could not read the data catalog.</p>
    <dl v-else class="dt__tiles">
      <div class="dt__tile">
        <dt class="tile-l">datasets</dt>
        <dd class="tile-v">{{ list ? list.datasets.length : '' }}<span v-if="!list" class="skel w-8 h-4" /></dd>
        <dd class="dt__sub">{{ list ? (kinds || 'none registered') : '' }}</dd>
      </div>
      <div class="dt__tile">
        <dt class="tile-l">recorder</dt>
        <dd class="tile-v">
          <template v-if="!rec"><span class="skel w-8 h-4" /></template>
          <template v-else-if="freshest !== null">{{ fmtAgeSeconds(freshest) }}<small> ago</small></template>
          <template v-else>—</template>
        </dd>
        <dd class="dt__sub">
          <template v-if="!rec" />
          <template v-else-if="!recorders.length">none configured</template>
          <template v-else-if="problems.length">
            <UIcon :name="problems[0]!.h === 'crashed' ? 'i-lucide-octagon-x' : 'i-lucide-clock-alert'" class="size-3 align-text-bottom" aria-hidden="true" />
            <NuxtLink to="/data/recorder">{{ problems.map((p) => `${p.r.name} ${HEALTH_META[p.h].label}`).join(', ') }}</NuxtLink>
          </template>
          <template v-else><NuxtLink to="/data/recorder">{{ live ? `${live} polling` : 'no status yet' }}</NuxtLink></template>
        </dd>
      </div>
    </dl>
  </section>
</template>

<style scoped>
.dt__more { display: inline-block; padding: 4px 0; margin-block: -4px; font-size: 11px; color: var(--color-accent); }
.dt__more:hover { text-decoration: underline; text-underline-offset: 3px; }
.dt__empty { padding: 12px 10px; font-size: 11px; color: var(--color-dim); }
.dt__tiles { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1px; background: var(--color-hair); }
.dt__tile { background: var(--color-panel); padding: 10px 12px; min-width: 0; min-height: 72px; display: flex; flex-direction: column; gap: 4px; }
.dt__sub { font-size: 10px; color: var(--color-dim); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dt__sub a:hover { color: var(--color-main); }
</style>
