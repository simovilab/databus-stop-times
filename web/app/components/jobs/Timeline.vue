<script setup lang="ts">
// Created → started → finished, with the waits between them.
import type { Job } from '~/types/api'

const props = defineProps<{ job: Job; now: number }>()

const steps = computed(() => {
  const j = props.job
  const ended = isTerminal(j.state)
  return [
    { name: 'Created', at: j.created_at, done: true },
    { name: 'Started', at: j.started_at ?? null, done: !!j.started_at },
    { name: ended ? JOB_STATE_META[j.state].label.replace(/^./, (c) => c.toUpperCase()) : 'Finished', at: j.finished_at ?? null, done: !!j.finished_at }
  ]
})
const wait = computed(() => fmtDuration(jobWaitMs(props.job, props.now)))
const run = computed(() => fmtDuration(jobDurationMs(props.job, props.now)))
</script>

<template>
  <div class="tl">
    <ol class="tl__steps">
      <li v-for="s in steps" :key="s.name" class="tl__step" :class="{ done: s.done }">
        <span class="tl__dot" aria-hidden="true" />
        <span class="tl__name">{{ s.name }}</span>
        <time class="tl__at" :datetime="s.at ?? undefined">{{ s.at ? fmtStamp(s.at) : '—' }}</time>
      </li>
    </ol>
    <div class="tl__sum">
      <div><span class="tile-l">Waited</span><span class="tl__v">{{ wait }}</span></div>
      <div><span class="tile-l">Ran</span><span class="tl__v">{{ run }}</span></div>
      <div><span class="tile-l">Exit code</span><span class="tl__v">{{ job.exit_code ?? '—' }}</span></div>
    </div>
  </div>
</template>

<style scoped>
.tl__steps { list-style: none; margin: 0; padding: 0; }
.tl__step { position: relative; display: grid; grid-template-columns: 14px 1fr auto; align-items: baseline; gap: 8px; padding: 4px 0; font-size: 11px; }
.tl__step + .tl__step::before {
  content: ""; position: absolute; left: 3px; top: -6px; height: 14px; width: 1px; background: var(--color-line);
}
.tl__dot { width: 7px; height: 7px; border: 1px solid var(--color-ref); align-self: center; }
.tl__step.done .tl__dot { background: var(--color-main); border-color: var(--color-main); }
.tl__name { color: var(--color-dim); }
.tl__step.done .tl__name { color: var(--color-main); }
.tl__at { color: var(--color-dim); font-variant-numeric: tabular-nums; text-align: right; }
.tl__sum { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1px; background: var(--color-line); border: 1px solid var(--color-line); margin-top: 10px; }
.tl__sum > div { background: var(--color-panel); padding: 6px 8px; display: flex; flex-direction: column; gap: 2px; }
.tl__v { font-size: 14px; color: var(--color-bright); font-variant-numeric: tabular-nums; }
</style>
