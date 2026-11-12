<script setup lang="ts">
// The file or URL half of registering static GTFS: a zip to upload (choose or drop), or a URL the server downloads.
const file = defineModel<File | null>('file', { default: null })
const url = defineModel<string>('url', { default: '' })
const props = defineProps<{ mode: 'upload' | 'url'; maxMb: number | null; fileError?: string; urlError?: string; progress: number | null }>()

const FIELD_UI = { label: 'field-label !mb-1', help: 'text-[10px] text-dim', error: 'text-[11px]' }
const input = ref<HTMLInputElement | null>(null)
const over = ref(false)
const tooBig = computed(() => (file.value && props.maxMb && file.value.size > props.maxMb * 2 ** 20 ? `This file is ${fmtMb(file.value.size)}; the limit is ${props.maxMb} MB.` : null))

function fmtMb(bytes: number): string {
  return bytes >= 2 ** 20 ? `${(bytes / 2 ** 20).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} kB`
}
function take(f: File | null | undefined) {
  file.value = f ?? null
}
function onDrop(e: DragEvent) {
  over.value = false
  take(e.dataTransfer?.files?.[0])
}
defineExpose({ tooBig })
</script>

<template>
  <UFormField v-if="mode === 'upload'" :ui="FIELD_UI" label="GTFS zip" name="file" required :error="tooBig ?? fileError" :help="maxMb ? `A .zip, up to ${maxMb} MB. It is validated and stored by the server.` : 'A .zip. It is validated and stored by the server.'">
    <div class="si" :class="{ 'si--over': over }" @dragover.prevent="over = true" @dragleave="over = false" @drop.prevent="onDrop">
      <input ref="input" type="file" accept=".zip,application/zip" class="sr-only" aria-label="GTFS zip file" @change="take(($event.target as HTMLInputElement).files?.[0])">
      <UIcon name="i-lucide-file-archive" class="si__ic" aria-hidden="true" />
      <p v-if="file" class="si__name">{{ file.name }} <span class="si__size">{{ fmtMb(file.size) }}</span></p>
      <p v-else class="si__hint">Drop a zip here, or</p>
      <UButton :label="file ? 'Choose another' : 'Choose a file'" size="xs" color="neutral" variant="outline" @click="input?.click()" />
      <div v-if="progress !== null" class="si__bar" role="progressbar" aria-label="Upload progress" aria-valuemin="0" aria-valuemax="100" :aria-valuenow="Math.round(progress * 100)">
        <span :style="{ width: `${Math.round(progress * 100)}%` }" />
      </div>
    </div>
  </UFormField>

  <UFormField v-else :ui="FIELD_UI" label="GTFS zip URL" name="url" required :error="urlError" help="The server downloads it, then validates and stores it.">
    <DataFeedCheck :url="url" kind="static" label="GTFS zip">
      <UInput v-model="url" size="sm" type="url" autocomplete="off" spellcheck="false" class="w-full" />
    </DataFeedCheck>
  </UFormField>
</template>

<style scoped>
.si { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; padding: 14px 12px; border: 1px dashed var(--color-line); background: var(--color-panel); transition: border-color 0.12s, background-color 0.12s; position: relative; }
.si--over { border-color: var(--color-accent); background: var(--color-raise); }
.si:has(input:focus-visible) { outline: 1px solid var(--color-accent); outline-offset: 2px; }
.si__ic { width: 16px; height: 16px; color: var(--color-dim); }
.si__hint { font-size: 11px; color: var(--color-dim); }
.si__name { font-size: 11px; color: var(--color-bright); overflow-wrap: anywhere; min-width: 0; flex: 1; }
.si__size { color: var(--color-dim); margin-left: 6px; }
.si__bar { flex-basis: 100%; height: 2px; background: var(--color-hair); }
.si__bar span { display: block; height: 100%; background: var(--color-accent); transition: width 0.15s; }
</style>
