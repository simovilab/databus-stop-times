<script setup lang="ts">
// The line shown after a form started a job, and the form's general errors.
import type { Job } from '~/types/api'
import type { FormErrors } from '~/utils/fieldErrors'

defineProps<{ job: Job | null; errors: FormErrors }>()
</script>

<template>
  <div>
    <p v-if="job" class="js__ok" role="status">
      <UIcon name="i-lucide-check" class="size-3.5 text-ok flex-none" aria-hidden="true" />
      <span>Started job <NuxtLink :to="`/jobs/${job.id}`" class="text-accent hover:underline">{{ shortJobId(job.id) }}</NuxtLink>. Follow it, or leave: it keeps running.</span>
    </p>
    <div v-if="errors.general.length" class="js__bad" role="alert">
      <p v-for="(m, i) in errors.general" :key="i">{{ m }}</p>
    </div>
  </div>
</template>

<style scoped>
.js__ok { display: flex; gap: 8px; align-items: center; font-size: 11px; color: var(--color-main); border-left: 2px solid var(--color-ok); padding: 4px 10px; }
.js__bad { font-size: 11px; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 4px 10px; }
</style>
