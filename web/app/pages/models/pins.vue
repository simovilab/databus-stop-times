<script setup lang="ts">
// Pins: which model each source serves, per pin. Rollback from a row, for operators.
import type { Pin } from '~/types/api'

useHead({ title: 'pins – models – stoptimes studio' })

const route = useRoute()
const router = useRouter()
const { data, error, status, refresh } = usePinList()
const { data: list } = useModelList()
const { isViewer } = useSession()

const sources = computed(() => data.value?.sources ?? [])
const source = computed<string>({
  get: () => {
    const q = route.query.source
    return typeof q === 'string' && sources.value.includes(q) ? q : ''
  },
  set: (v) => router.replace({ query: { ...route.query, source: v || undefined } })
})

const ORDER = (p: string) => (p === 'global' ? 0 : p.startsWith('route:') ? 1 : 2)
const pins = computed<Pin[]>(() =>
  (data.value?.pins ?? [])
    .filter((p) => !source.value || p.source === source.value)
    .sort((a, b) => a.source.localeCompare(b.source) || ORDER(a.pin) - ORDER(b.pin) || a.pin.localeCompare(b.pin, undefined, { numeric: true }))
)
const showSource = computed(() => !source.value && sources.value.length > 1)
const firstLoad = computed(() => !data.value && status.value === 'pending')
const registry = computed(() => list.value?.registry ?? null)
// Unknown registry (still loading): offer rollback; the server has the last word.
const canChange = computed(() => registry.value?.can_promote !== false)

const target = ref<Pin | null>(null)
const open = computed({ get: () => target.value !== null, set: (v) => { if (!v) target.value = null } })
</script>

<template>
  <div class="pn">
    <div class="pn__head">
      <h1 class="sec-h flex-1 !my-0">Pins</h1>
      <UButton label="Refresh" icon="i-lucide-refresh-cw" size="xs" color="neutral" variant="outline" :loading="status === 'pending' && !!data" @click="() => refresh()" />
    </div>
    <p class="pn__lede">
      A pin decides which model answers for a source: for every trip, one route, one direction of a route, or one trip.
      The most specific pin wins.
    </p>
    <p v-if="registry && !registry.can_promote" class="pn__note">
      Rollback is not available on this registry{{ registry.reason ? `: ${registry.reason}` : '.' }}
    </p>

    <UAlert v-if="error && !data" color="error" variant="subtle" title="Could not read the pins." :description="error.message" class="mb-3">
      <template #actions><UButton label="Try again" size="xs" variant="outline" @click="() => refresh()" /></template>
    </UAlert>

    <div v-if="sources.length > 1" class="pn__sources" role="group" aria-label="Source">
      <button type="button" class="chip" :class="{ on: !source }" :aria-pressed="!source" @click="source = ''">all sources</button>
      <button v-for="s in sources" :key="s" type="button" class="chip" :class="{ on: source === s }" :aria-pressed="source === s" @click="source = s">{{ s }}</button>
    </div>

    <div v-if="firstLoad" class="panel" aria-busy="true" aria-label="Loading pins">
      <table class="rtable"><tbody><tr v-for="i in 4" :key="i"><td><span class="skel" :style="{ width: `${30 + i * 12}%` }" /></td></tr></tbody></table>
    </div>

    <div v-else-if="pins.length" class="panel overflow-x-auto">
      <table class="rtable" aria-label="Pins">
        <thead>
          <tr>
            <th v-if="showSource" scope="col">Source</th>
            <th scope="col">Pin</th>
            <th scope="col">Serves</th>
            <th scope="col" class="num">Promotions</th>
            <th scope="col" class="num"><span class="sr-only">Actions</span></th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="p in pins" :key="`${p.source}|${p.pin}`">
            <td v-if="showSource" class="text-dim">{{ p.source }}</td>
            <td class="whitespace-nowrap"><span class="text-bright">{{ p.pin }}</span> <span class="pn__desc">{{ describePin(p.pin) }}</span></td>
            <td class="pn__art">
              <template v-if="p.artifact_id">
                <NuxtLink v-if="p.artifact_exists" :to="`/models/${encodeURIComponent(p.artifact_id)}`" class="pn__link">{{ p.artifact_id }}</NuxtLink>
                <span v-else class="pn__missing">
                  <span class="text-main">{{ p.artifact_id }}</span>
                  <span class="pn__flag"><UIcon name="i-lucide-circle-alert" class="size-3" aria-hidden="true" /> missing from registry</span>
                </span>
              </template>
              <span v-else class="text-dim">nothing</span>
            </td>
            <td class="num">{{ p.promotions }}</td>
            <td class="num whitespace-nowrap">
              <template v-if="p.can_rollback && canChange">
                <ShellReadOnly v-if="isViewer" what="Rolling back a pin" />
                <UButton v-else label="Roll back" icon="i-lucide-undo-2" size="xs" color="neutral" variant="ghost" class="-my-1" :aria-label="`Roll back ${p.pin} on ${p.source}`" @click="target = p" />
              </template>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-else-if="data && !sources.length" class="pn__empty">
      <p class="text-bright">No agency profiles yet.</p>
      <p class="mt-2 max-w-[60ch]">A source gets a profile, and its first pin, when a model is promoted for it. Open a model in the registry to promote it.</p>
    </div>
    <div v-else-if="data" class="pn__empty">
      <p>Nothing is pinned{{ source ? ` for ${source}` : '' }}.</p>
    </div>

    <USlideover v-if="!isViewer" v-model:open="open" title="Roll back pin" description="Returns the pin to the model it served before the last promotion.">
      <template #body>
        <LazyModelsRollbackForm v-if="target" :key="`${target.source}|${target.pin}`" :pin="target" @close="target = null" />
      </template>
    </USlideover>
  </div>
</template>

<style scoped>
.pn { padding: 12px; }
.pn__head { display: flex; align-items: center; gap: 12px; margin-bottom: 6px; }
.pn__lede { font-size: 11px; line-height: 1.65; color: var(--color-dim); max-width: 80ch; margin-bottom: 10px; }
.pn__note { font-size: 11px; color: var(--color-main); margin-bottom: 10px; }
.pn__sources { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 10px; }
.pn__desc { font-size: 10px; color: var(--color-dim); margin-left: 6px; }
.pn__art { max-width: 0; width: 50%; }
.pn__link, .pn__missing > span:first-child { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pn__link { color: var(--color-bright); }
.pn__link:hover { color: var(--color-accent); }
.pn__flag { display: inline-flex; align-items: center; gap: 4px; font-size: 10px; color: var(--color-warn); }
.pn__empty { padding: 48px 4px; font-size: 12px; line-height: 1.7; color: var(--color-dim); }
</style>
