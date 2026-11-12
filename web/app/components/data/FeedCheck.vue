<script setup lang="ts">
// "Check" beside a feed URL: fetches it through the server and says what is there. Nothing is stored.
import { ApiError } from '~/composables/useApi'
import type { FeedCheck } from '~/types/api'

const props = defineProps<{ url: string; kind?: 'realtime' | 'static'; label: string }>()
const api = useApi()

const busy = ref(false)
const result = ref<FeedCheck | null>(null)
const problem = ref<string | null>(null)
const checkedUrl = ref('')

const url = computed(() => props.url.trim())
const stale = computed(() => (result.value || problem.value) && checkedUrl.value !== url.value)

async function run() {
  if (busy.value || !url.value) return
  busy.value = true
  result.value = null
  problem.value = null
  checkedUrl.value = url.value
  try {
    result.value = await api.checkFeed({ url: url.value, kind: props.kind })
  } catch (e) {
    problem.value = e instanceof ApiError ? (typeof e.detail === 'string' || e.status === null ? e.message : 'The URL was not accepted.') : 'The check failed.'
  } finally {
    busy.value = false
  }
}

const details = computed(() => {
  const r = result.value
  if (!r) return []
  const out: string[] = []
  if (r.realtime) {
    const c = r.realtime.counts
    out.push(`${c.vehicle_positions ?? 0} vehicles`, `${c.trip_updates ?? 0} trip updates`, `${c.alerts ?? 0} alerts`)
    if (r.realtime.age_s != null) out.push(`${Math.round(r.realtime.age_s)} s old`)
    const routes = r.realtime.sample_route_ids ?? []
    if (routes.length) out.push(`routes ${routes.join(', ')}`)
  } else if (r.static) {
    out.push(`${r.static.tables.length} tables`)
    if (r.static.missing_required.length) out.push(`missing ${r.static.missing_required.join(', ')}`)
  }
  return out
})
const good = computed(() => !!result.value?.recognised && !result.value?.static?.missing_required.length)

defineExpose({ run })
</script>

<template>
  <div class="fc">
    <div class="fc__row">
      <div class="fc__in"><slot /></div>
      <UButton label="Check" icon="i-lucide-activity" size="sm" color="neutral" variant="outline" :loading="busy" :disabled="!url" :aria-label="`Check the ${label} URL`" @click="run" />
    </div>
    <div class="fc__out" aria-live="polite">
      <p v-if="problem" class="fc__line fc__line--bad" role="alert">
        <UIcon name="i-lucide-circle-alert" class="fc__ic" aria-hidden="true" /><span>{{ problem }}</span>
      </p>
      <template v-else-if="result">
        <p class="fc__line" :class="good ? 'fc__line--ok' : 'fc__line--warn'">
          <UIcon :name="good ? 'i-lucide-check' : 'i-lucide-triangle-alert'" class="fc__ic" aria-hidden="true" />
          <span>{{ result.summary }}<span v-if="stale" class="fc__old"> (for the URL before your edit)</span></span>
        </p>
        <p v-if="details.length" class="fc__detail">{{ details.join(' · ') }}</p>
      </template>
    </div>
  </div>
</template>

<style scoped>
.fc { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.fc__row { display: flex; gap: 8px; align-items: flex-start; }
.fc__in { flex: 1; min-width: 0; }
.fc__out { min-width: 0; }
.fc__out:empty { display: none; }
.fc__line { display: flex; gap: 6px; align-items: baseline; font-size: 11px; color: var(--color-main); border-left: 2px solid var(--color-line); padding: 2px 10px; overflow-wrap: anywhere; }
.fc__line--ok { border-left-color: var(--color-ok); }
.fc__line--warn { border-left-color: var(--color-warn); }
.fc__line--bad { border-left-color: var(--color-err); color: var(--color-err); }
.fc__ic { flex: none; width: 12px; height: 12px; transform: translateY(1px); }
.fc__detail { margin-top: 2px; padding-left: 12px; font-size: 10px; color: var(--color-dim); overflow-wrap: anywhere; }
.fc__old { color: var(--color-dim); }
</style>
