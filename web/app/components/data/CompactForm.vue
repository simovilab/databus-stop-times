<script setup lang="ts">
// Compact recordings (`record.compact`): spool files into the object store's archive.
// Defaults to a dry run; a real run writes to the object store.
import { COMPACT_FEEDS } from '~/types/api'

const FIELDS = ['feeds', 'since', 'until', 'dry_run', 'force', 'workers', 'alias', 'bucket'] as const
const FIELD_UI = { label: 'field-label !mb-1', help: 'text-[10px] text-dim', error: 'text-[11px]' }
const { data: options } = useDataOptions()
const { busy, started, errors, err, submit } = useStartJob('record.compact', FIELDS)

const feeds = computed<readonly string[]>(() => (options.value?.recorder_feeds.length ? options.value.recorder_feeds : COMPACT_FEEDS))
const form = reactive({ feeds: [] as string[], since: '', until: '', dry_run: true, force: false, workers: '', alias: '', bucket: '' })
const advanced = ref(false)

function toggle(f: string) {
  form.feeds = form.feeds.includes(f) ? form.feeds.filter((x) => x !== f) : [...form.feeds, f]
}

async function onSubmit() {
  const c: Record<string, unknown> = { dry_run: form.dry_run, force: form.force }
  if (form.feeds.length) c.feeds = form.feeds
  if (form.since) c.since = form.since
  if (form.until) c.until = form.until
  if (form.workers.trim()) c.workers = /^-?\d+$/.test(form.workers.trim()) ? Number(form.workers.trim()) : form.workers.trim()
  if (form.alias.trim()) c.alias = form.alias.trim()
  if (form.bucket.trim()) c.bucket = form.bucket.trim()
  await submit(c)
}
</script>

<template>
  <form class="cf" novalidate @submit.prevent="onSubmit">
    <p class="cf__lede">Moves the recorded spool files into the object store as daily archives. With a dry run, it only lists what it would do.</p>

    <fieldset class="cf__feeds">
      <legend class="field-label">Feeds</legend>
      <button v-for="f in feeds" :key="f" type="button" class="chip" :class="{ on: form.feeds.includes(f) }" :aria-pressed="form.feeds.includes(f)" @click="toggle(f)">{{ f }}</button>
      <p class="cf__help">{{ form.feeds.length ? '' : 'None picked: every feed.' }}</p>
      <p v-if="err('feeds')" class="cf__bad" role="alert">{{ err('feeds') }}</p>
    </fieldset>

    <div class="cf__row">
      <UFormField :ui="FIELD_UI" label="Since" name="since" :error="err('since')" help="Optional, inclusive">
        <UInput v-model="form.since" type="date" size="sm" class="w-full" />
      </UFormField>
      <UFormField :ui="FIELD_UI" label="Until" name="until" :error="err('until')" help="Optional, inclusive">
        <UInput v-model="form.until" type="date" size="sm" class="w-full" />
      </UFormField>
    </div>

    <label class="cf__check">
      <input v-model="form.dry_run" type="checkbox" class="cf__box">
      <span>Dry run: write nothing</span>
    </label>
    <p v-if="!form.dry_run" class="cf__warn" role="status">
      <UIcon name="i-lucide-triangle-alert" class="size-3.5 flex-none" aria-hidden="true" />
      <span>A real run writes to the object store, and can replace archives it has already made{{ form.force ? ', and Force is on' : '' }}. Do a dry run first.</span>
    </p>
    <p v-if="err('dry_run')" class="cf__bad" role="alert">{{ err('dry_run') }}</p>

    <button type="button" class="cf__more" :aria-expanded="advanced" @click="advanced = !advanced">
      <UIcon name="i-lucide-chevron-right" class="cf__chev size-3" :class="{ open: advanced }" aria-hidden="true" /> More options
    </button>
    <div v-if="advanced" class="cf__adv">
      <label class="cf__check">
        <input v-model="form.force" type="checkbox" class="cf__box">
        <span>Force: rebuild days that are already compacted</span>
      </label>
      <p v-if="err('force')" class="cf__bad" role="alert">{{ err('force') }}</p>
      <div class="cf__row">
        <UFormField :ui="FIELD_UI" label="Workers" name="workers" :error="err('workers')" help="1 to 64">
          <UInput v-model="form.workers" size="sm" inputmode="numeric" class="w-full" />
        </UFormField>
        <UFormField :ui="FIELD_UI" label="Alias" name="alias" :error="err('alias')" help="The server's mc alias">
          <UInput v-model="form.alias" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
        </UFormField>
      </div>
      <UFormField :ui="FIELD_UI" label="Bucket" name="bucket" :error="err('bucket')" help="Empty: the server's default">
        <UInput v-model="form.bucket" size="sm" autocomplete="off" spellcheck="false" class="w-full" />
      </UFormField>
    </div>

    <DataJobStarted :job="started" :errors="errors" />
    <div class="cf__actions">
      <UButton type="submit" :label="form.dry_run ? 'Dry run' : 'Compact now'" :icon="form.dry_run ? 'i-lucide-scan-search' : 'i-lucide-archive'" size="sm"
        :color="form.dry_run ? 'primary' : 'warning'" :loading="busy" />
    </div>
  </form>
</template>

<style scoped>
.cf { display: flex; flex-direction: column; gap: 14px; padding: 12px; }
.cf__lede { font-size: 11px; line-height: 1.65; color: var(--color-main); }
.cf__feeds { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; min-width: 0; }
.cf__feeds legend { width: 100%; margin-bottom: 6px; padding: 0; }
.cf__help { font-size: 10px; color: var(--color-dim); }
.cf__row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
@media (max-width: 480px) { .cf__row { grid-template-columns: 1fr; } }
.cf__check { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--color-main); cursor: pointer; }
.cf__box { accent-color: var(--color-accent); }
.cf__warn { display: flex; gap: 8px; align-items: flex-start; font-size: 11px; line-height: 1.6; color: var(--color-main); border-left: 2px solid var(--color-warn); padding: 4px 10px; }
.cf__warn :deep(svg) { color: var(--color-warn); margin-top: 2px; }
.cf__bad { font-size: 11px; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; }
.cf__more { min-height: 24px; display: inline-flex; align-items: center; gap: 6px; align-self: flex-start; font-size: 10px; letter-spacing: 0.1em; text-transform: uppercase; color: var(--color-dim); }
.cf__more:hover { color: var(--color-main); }
.cf__chev { transition: transform 0.15s; }
.cf__chev.open { transform: rotate(90deg); }
.cf__adv { display: flex; flex-direction: column; gap: 14px; }
.cf__actions { display: flex; justify-content: flex-end; padding-top: 6px; border-top: 1px solid var(--color-hair); }
</style>
