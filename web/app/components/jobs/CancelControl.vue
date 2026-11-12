<script setup lang="ts">
// Cancel with an in-page confirmation (never window.confirm). Emits the updated job.
import type { Job } from '~/types/api'
import { ApiError } from '~/composables/useApi'

const props = defineProps<{ jobId: string }>()
const emit = defineEmits<{ cancelled: [job: Job]; gone: [] }>()

const api = useApi()
const asking = ref(false)
const busy = ref(false)
const error = ref<string | null>(null)
const confirmBtn = ref<{ $el: HTMLElement } | null>(null)
const askBtn = ref<{ $el: HTMLElement } | null>(null)

// Closing the question hands focus back to the button that opened it.
function dismiss() {
  asking.value = false
  nextTick(() => askBtn.value?.$el?.focus())
}

function ask() {
  asking.value = true
  error.value = null
  nextTick(() => confirmBtn.value?.$el?.focus())
}

async function confirm() {
  busy.value = true
  error.value = null
  try {
    emit('cancelled', await api.cancelJob(props.jobId))
    asking.value = false
  } catch (e) {
    if (e instanceof ApiError && e.status === 409) {
      error.value = 'This job had already finished.'
      emit('gone')
    } else {
      error.value = e instanceof ApiError ? e.message : 'Could not cancel the job.'
    }
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div class="cancel">
    <UButton v-if="!asking" ref="askBtn" label="Cancel job" icon="i-lucide-square" color="neutral" variant="outline" size="xs" @click="ask" />
    <div v-else class="cancel__ask" role="group" aria-label="Confirm cancel" @keydown.esc="dismiss">
      <span class="cancel__q">Stop this job? Its log so far is kept.</span>
      <UButton label="Keep running" color="neutral" variant="ghost" size="xs" :disabled="busy" @click="dismiss" />
      <UButton ref="confirmBtn" label="Cancel job" color="error" variant="solid" size="xs" :loading="busy" @click="confirm" />
    </div>
    <p v-if="error" class="cancel__err" role="alert">{{ error }}</p>
  </div>
</template>

<style scoped>
.cancel { display: flex; flex-direction: column; align-items: flex-end; gap: 4px; }
.cancel__ask {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: flex-end; gap: 6px;
  padding: 4px 4px 4px 10px;
  border: 1px solid color-mix(in oklab, var(--color-err) 45%, var(--color-line));
  background: color-mix(in oklab, var(--color-err) 7%, var(--color-panel));
}
.cancel__q { font-size: 11px; color: var(--color-bright); }
.cancel__err { font-size: 11px; color: var(--color-err); }
</style>
