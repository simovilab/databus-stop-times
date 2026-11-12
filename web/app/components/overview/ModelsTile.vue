<script setup lang="ts">
// Overview: the registry in three numbers.
const { data: list, error } = useModelList()
const { data: pins } = usePinList()

const best = computed(() => {
  const scored = (list.value?.models ?? []).filter((m) => m.metric !== null)
  return scored.length ? scored.reduce((a, b) => (b.metric! < a.metric! ? b : a)) : null
})
const pinned = computed(() => (pins.value?.pins ?? []).filter((p) => p.artifact_id).length)
</script>

<template>
  <section class="panel" aria-labelledby="ov-models">
    <div class="panel-header">
      <h2 id="ov-models" class="micro-label">Models</h2>
      <NuxtLink to="/models" class="mt__more">Registry</NuxtLink>
    </div>
    <p v-if="error && !list" class="mt__empty">Could not read the model registry.</p>
    <dl v-else class="mt__tiles">
      <div class="mt__tile">
        <dt class="tile-l">models</dt>
        <dd class="tile-v">{{ list ? list.models.length : '' }}<span v-if="!list" class="skel w-8 h-4" /></dd>
      </div>
      <div class="mt__tile">
        <dt class="tile-l">best test MAE</dt>
        <dd class="tile-v">
          <template v-if="best">{{ best.metric!.toFixed(1) }}<small> s</small></template>
          <template v-else-if="list">—</template>
          <span v-else class="skel w-12 h-4" />
        </dd>
        <dd v-if="best" class="mt__sub"><NuxtLink :to="`/models/${encodeURIComponent(best.artifact_id)}`" :title="best.artifact_id">{{ best.artifact_id }}</NuxtLink></dd>
      </div>
      <div class="mt__tile">
        <dt class="tile-l">pins</dt>
        <dd class="tile-v">{{ pins ? pinned : '' }}<span v-if="!pins" class="skel w-8 h-4" /></dd>
        <dd v-if="pins" class="mt__sub"><NuxtLink to="/models/pins">{{ pins.sources.length }} {{ pins.sources.length === 1 ? 'source' : 'sources' }}</NuxtLink></dd>
      </div>
    </dl>
  </section>
</template>

<style scoped>
.mt__more { display: inline-block; padding: 4px 0; margin-block: -4px; font-size: 11px; color: var(--color-accent); }
.mt__more:hover { text-decoration: underline; text-underline-offset: 3px; }
.mt__empty { padding: 12px 10px; font-size: 11px; color: var(--color-dim); }
.mt__tiles { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1px; background: var(--color-hair); }
.mt__tile { background: var(--color-panel); padding: 10px 12px; min-width: 0; min-height: 72px; display: flex; flex-direction: column; gap: 4px; }
.mt__sub { font-size: 10px; color: var(--color-dim); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mt__sub a:hover { color: var(--color-main); }
</style>
