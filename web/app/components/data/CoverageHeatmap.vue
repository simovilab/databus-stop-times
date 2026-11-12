<script setup lang="ts">
// One cell per UTC day, one hue (the accent) from faint to full. Days the API did not return stay empty.
import type { DayCount } from '~/types/api'

const props = defineProps<{ perDay: readonly DayCount[] }>()

const weeks = computed(() => heatWeeks(props.perDay))
const months = computed(() => weeks.value.map((w, i) => monthLabel(w.start, i ? weeks.value[i - 1]!.start : null)))
const max = computed(() => Math.max(0, ...props.perDay.map((d) => d.rows)))
const hovered = ref<{ day: string; rows: number | null } | null>(null)

const summary = computed(() => `Calendar of rows per day, ${props.perDay.length} days with data. The table view lists the same days.`)
const tip = (day: string, rows: number | null) => (rows === null ? `${day}: no rows` : `${day}: ${rows.toLocaleString()} ${rows === 1 ? 'row' : 'rows'}`)
</script>

<template>
  <div class="hm">
    <div class="hm__scroll">
      <div class="hm__grid" role="img" :aria-label="summary" @mouseleave="hovered = null">
        <div class="hm__days" aria-hidden="true">
          <span v-for="(d, i) in WEEKDAYS" :key="d" :class="{ 'hm__d--hide': i % 2 === 1 }">{{ d }}</span>
        </div>
        <div v-for="(w, wi) in weeks" :key="w.start" class="hm__week">
          <span class="hm__month" aria-hidden="true">{{ months[wi] }}</span>
          <template v-for="(c, ci) in w.cells" :key="ci">
            <span v-if="c" class="hm__cell" :class="`l${c.level}`" :title="tip(c.day, c.rows)"
              @mouseenter="hovered = { day: c.day, rows: c.rows }" />
            <span v-else class="hm__pad" />
          </template>
        </div>
      </div>
    </div>

    <div class="hm__foot">
      <p class="hm__read" aria-hidden="true">{{ hovered ? tip(hovered.day, hovered.rows) : 'Hover a day for its rows.' }}</p>
      <div class="hm__legend" aria-hidden="true">
        <span>fewer</span>
        <span class="hm__cell l0" /><span class="hm__cell l1" /><span class="hm__cell l2" /><span class="hm__cell l3" /><span class="hm__cell l4" />
        <span>more (up to {{ max.toLocaleString() }})</span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.hm { --cell: 13px; --gap: 3px; padding: 12px 10px 10px; }
.hm__scroll { overflow-x: auto; padding-bottom: 4px; }
.hm__grid { display: inline-flex; gap: var(--gap); align-items: flex-start; min-width: min-content; }
.hm__days, .hm__week { display: flex; flex-direction: column; gap: var(--gap); }
.hm__days { padding-top: 16px; font-size: 9px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--color-dim); margin-right: 4px; }
.hm__days span { height: var(--cell); line-height: var(--cell); }
.hm__d--hide { visibility: hidden; }
.hm__month { height: 13px; margin-bottom: 3px; font-size: 9px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--color-dim); white-space: nowrap; overflow: visible; }
.hm__cell, .hm__pad { display: block; width: var(--cell); height: var(--cell); }
.hm__cell { border: 1px solid var(--color-hair); background: var(--color-track); }
.hm__cell:hover { outline: 1px solid var(--color-bright); outline-offset: 1px; }
.l1 { background: color-mix(in oklab, var(--color-accent) 22%, var(--color-track)); border-color: transparent; }
.l2 { background: color-mix(in oklab, var(--color-accent) 45%, var(--color-track)); border-color: transparent; }
.l3 { background: color-mix(in oklab, var(--color-accent) 70%, var(--color-track)); border-color: transparent; }
.l4 { background: var(--color-accent); border-color: transparent; }
.hm__foot { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 6px 16px; margin-top: 8px; font-size: 10px; color: var(--color-dim); }
.hm__read { min-height: 1.4em; color: var(--color-main); font-variant-numeric: tabular-nums; }
.hm__legend { display: inline-flex; align-items: center; gap: 3px; }
.hm__legend span:first-child { margin-right: 4px; }
.hm__legend span:last-child { margin-left: 4px; }
</style>
