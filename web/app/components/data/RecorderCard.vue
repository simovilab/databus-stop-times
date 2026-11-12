<script setup lang="ts">
// One recorder: its state, the counters per feed from the last run, and the local spools.
import type { RecorderStatus, RecorderSummary } from '~/types/api'

const props = defineProps<{ summary: RecorderSummary; now: number }>()
const api = useApi()

const { data, error, refresh } = useAsyncData<RecorderStatus | null>(
  () => `recorder:${props.summary.name}`, () => api.getRecorder(props.summary.name), { default: () => null }
)
defineExpose({ refresh })

const health = computed(() => recorderHealth(props.summary, props.now))
const meta = computed(() => HEALTH_META[health.value])
const age = computed(() => pollAgeSeconds(props.summary, props.now))
const spools = computed(() => data.value?.spools ?? [])
const feeds = computed(() => Object.entries(data.value?.feeds ?? {}))
const feedLabel = (k: string) => k.replace(/_/g, ' ')
</script>

<template>
  <section class="panel" :aria-labelledby="`rc-${summary.name}`">
    <div class="panel-header">
      <h2 :id="`rc-${summary.name}`" class="rc__name">{{ summary.name }}</h2>
      <span class="rc__state" :class="`h-${health}`">
        <span :class="meta.led" aria-hidden="true" />
        <UIcon :name="meta.icon" class="size-3.5" aria-hidden="true" />
        {{ meta.label }}<template v-if="summary.state && summary.state.toLowerCase() !== meta.label"> ({{ summary.state }})</template>
      </span>
    </div>

    <p v-if="health === 'stale'" class="rc__warn" role="status">
      <UIcon name="i-lucide-clock-alert" class="size-3.5" aria-hidden="true" />
      No poll for {{ fmtAgeSeconds(age) }}. The recorder may have stopped without saying so.
    </p>
    <p v-else-if="health === 'none'" class="rc__none">This source has an agency file but no recorder has written a status yet.</p>

    <dl class="rc__kv">
      <div class="kv-row"><dt class="k">last poll</dt><dd class="v">
        <template v-if="summary.last_poll_utc"><time :datetime="summary.last_poll_utc" :title="fmtStamp(summary.last_poll_utc)">{{ fmtAgeSeconds(age) }} ago</time></template><template v-else>—</template>
      </dd></div>
      <div class="kv-row"><dt class="k">status written</dt><dd class="v">{{ summary.updated_at ? fmtAgo(summary.updated_at, now) : '—' }}</dd></div>
      <template v-if="data">
        <div v-if="data.run_id" class="kv-row"><dt class="k">run</dt><dd class="v rc__wrap">{{ data.run_id }}</dd></div>
        <div v-if="data.stopped_reason" class="kv-row"><dt class="k">stopped because</dt><dd class="v rc__wrap">{{ data.stopped_reason }}</dd></div>
        <div v-if="data.last_event" class="kv-row"><dt class="k">last event</dt><dd class="v rc__wrap">{{ data.last_event }}</dd></div>
      </template>
    </dl>
    <p v-if="data?.error" class="rc__bad" role="alert">{{ data.error }}</p>
    <UAlert v-if="error && !data" color="error" variant="subtle" title="Could not read this recorder." :description="error.message" class="m-3" />

    <div v-if="feeds.length" class="overflow-x-auto">
      <table class="rtable">
        <caption class="sr-only">Counters per feed from the last run</caption>
        <thead>
          <tr>
            <th scope="col">Feed</th><th scope="col" class="num">Polls</th><th scope="col" class="num">Written</th>
            <th scope="col" class="num hidden sm:table-cell">Unchanged</th><th scope="col" class="num">Errors</th>
            <th scope="col" class="hidden md:table-cell">Last poll</th><th scope="col" class="hidden md:table-cell">Last success</th>
          </tr>
        </thead>
        <tbody>
          <template v-for="[k, f] in feeds" :key="k">
            <tr>
              <td class="text-bright">{{ feedLabel(k) }}</td>
              <td class="num">{{ fmtInt(f.polls) }}</td><td class="num">{{ fmtInt(f.written) }}</td>
              <td class="num hidden sm:table-cell">{{ fmtInt(f.skipped_unchanged) }}</td>
              <td class="num" :class="{ 'text-err': f.errors > 0 }">{{ fmtInt(f.errors) }}</td>
              <td class="hidden md:table-cell text-dim">{{ f.last_poll_utc ? fmtAgo(f.last_poll_utc, now) : '—' }}</td>
              <td class="hidden md:table-cell text-dim">{{ f.last_success_utc ? fmtAgo(f.last_success_utc, now) : '—' }}</td>
            </tr>
            <tr v-if="f.last_error" class="rc__errrow"><td colspan="7"><UIcon name="i-lucide-triangle-alert" class="size-3 text-err" aria-hidden="true" /> <span class="text-dim">last error:</span> {{ f.last_error }}</td></tr>
          </template>
        </tbody>
      </table>
    </div>
    <p v-else-if="data && health !== 'none'" class="rc__none">The status file holds no per-feed counters.</p>

    <div v-if="spools.length" class="overflow-x-auto">
      <table class="rtable">
        <caption class="sr-only">Local spools</caption>
        <thead>
          <tr><th scope="col">Spool</th><th scope="col" class="num">Rows</th><th scope="col" class="num">Size</th><th scope="col" class="hidden sm:table-cell">Oldest</th><th scope="col" class="hidden sm:table-cell">Newest</th></tr>
        </thead>
        <tbody>
          <tr v-for="s in spools" :key="s.feed">
            <td class="text-bright">{{ feedLabel(s.feed) }}</td>
            <td class="num">{{ fmtInt(s.rows) }}</td><td class="num">{{ fmtBytes(s.bytes) }}</td>
            <td class="hidden sm:table-cell text-dim">{{ s.oldest_ts ? fmtStamp(s.oldest_ts) : '—' }}</td>
            <td class="hidden sm:table-cell text-dim">{{ s.newest_ts ? fmtStamp(s.newest_ts) : '—' }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p v-if="data?.spool_error" class="rc__bad" role="alert">Spool unreadable: {{ data.spool_error }}</p>
  </section>
</template>

<style scoped>
.rc__name { font-size: 12px; color: var(--color-bright); font-weight: 400; overflow-wrap: anywhere; }
.rc__state { display: inline-flex; align-items: center; gap: 6px; font-size: 11px; color: var(--color-main); white-space: nowrap; }
.h-stale { color: var(--color-warn); }
.h-crashed { color: var(--color-err); }
.rc__warn { display: flex; gap: 8px; align-items: center; margin: 10px; font-size: 11px; color: var(--color-main); border-left: 2px solid var(--color-warn); padding: 4px 10px; }
.rc__warn :deep(svg) { color: var(--color-warn); }
.rc__bad { margin: 8px 10px; font-size: 11px; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; overflow-wrap: anywhere; }
.rc__none { padding: 10px 12px; font-size: 11px; color: var(--color-dim); }
.rc__kv { padding: 4px 10px 8px; }
.rc__wrap { min-width: 0; overflow-wrap: anywhere; text-align: right; }
.rc__errrow td { font-size: 10px; color: var(--color-main); overflow-wrap: anywhere; }
</style>
