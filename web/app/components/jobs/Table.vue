<script setup lang="ts">
// Jobs as a table. Each row links to the job; the whole row is clickable too.
import type { Job } from '~/types/api'

defineProps<{ jobs: readonly Job[]; now: number; compact?: boolean }>()
const router = useRouter()
</script>

<template>
  <div class="overflow-x-auto">
    <table class="rtable" aria-label="Jobs">
      <thead>
        <tr>
          <th scope="col">State</th>
          <th scope="col">Job</th>
          <th v-if="!compact" scope="col" class="hidden md:table-cell">Kind</th>
          <th v-if="!compact" scope="col" class="hidden lg:table-cell">Started by</th>
          <th scope="col" class="hidden sm:table-cell">Started</th>
          <th scope="col" class="num">Duration</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="j in jobs" :key="j.id" class="cursor-pointer" @click="router.push(`/jobs/${j.id}`)">
          <td><JobsStateBadge :state="j.state" /></td>
          <td class="min-w-0">
            <NuxtLink :to="`/jobs/${j.id}`" class="jt__name" @click.stop>{{ j.label || JOB_KIND_LABEL[j.kind] }}</NuxtLink>
            <span class="jt__id">{{ shortJobId(j.id) }}</span>
          </td>
          <td v-if="!compact" class="hidden md:table-cell text-dim">{{ j.kind }}</td>
          <td v-if="!compact" class="hidden lg:table-cell text-dim">{{ j.started_by }}</td>
          <td class="hidden sm:table-cell text-dim whitespace-nowrap">
            <time :datetime="j.started_at ?? j.created_at" :title="fmtStamp(j.started_at ?? j.created_at)">
              {{ fmtAgo(j.started_at ?? j.created_at, now) }}
            </time>
          </td>
          <td class="num whitespace-nowrap" :class="isTerminal(j.state) ? 'text-main' : 'text-bright'">
            {{ fmtDuration(jobDurationMs(j, now)) }}
          </td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<style scoped>
.jt__name { color: var(--color-bright); }
.jt__name:hover { text-decoration: underline; text-underline-offset: 3px; text-decoration-color: var(--color-ref); }
.jt__id { margin-left: 8px; color: var(--color-dim); font-size: 10px; }
</style>
