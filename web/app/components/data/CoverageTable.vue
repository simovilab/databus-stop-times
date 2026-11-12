<script setup lang="ts">
// The same days as the calendar, as a table (also the screen-reader view).
import type { DayCount } from '~/types/api'

const props = defineProps<{ perDay: readonly DayCount[] }>()
const max = computed(() => Math.max(1, ...props.perDay.map((d) => d.rows)))
const weekday = (day: string) => WEEKDAYS[(new Date(`${day}T00:00:00Z`).getUTCDay() + 6) % 7]
</script>

<template>
  <div class="ct">
    <table class="rtable">
      <caption class="sr-only">Rows per day, UTC</caption>
      <thead>
        <tr><th scope="col">Day</th><th scope="col" class="hidden sm:table-cell">Weekday</th><th scope="col" class="num">Rows</th><th scope="col" class="ct__bar-h"><span class="sr-only">Share of the busiest day</span></th></tr>
      </thead>
      <tbody>
        <tr v-for="d in perDay" :key="d.day">
          <td class="text-main whitespace-nowrap">{{ d.day }}</td>
          <td class="hidden sm:table-cell text-dim">{{ weekday(d.day) }}</td>
          <td class="num">{{ d.rows.toLocaleString() }}</td>
          <td class="ct__bar-c" aria-hidden="true"><span class="ct__bar" :style="{ width: `${Math.max(2, (d.rows / max) * 100)}%` }" /></td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<style scoped>
.ct { max-height: 360px; overflow: auto; }
.ct :deep(th) { position: sticky; top: 0; background: var(--color-panel); }
.ct__bar-h, .ct__bar-c { width: 40%; }
.ct__bar-c { padding-right: 12px; }
.ct__bar { display: block; height: 4px; background: color-mix(in oklab, var(--color-accent) 60%, var(--color-track)); }
@media (max-width: 480px) { .ct__bar-h, .ct__bar-c { display: none; } }
</style>
