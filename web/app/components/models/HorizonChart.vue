<script setup lang="ts">
// MAE per horizon bucket as plain bars: one hue, exact value on each bar, the
// sample count on hover or focus. Few buckets, so no library and no axis
// ticks are needed: the labels are the scale. Loaded lazily by the model card.
import type { HorizonScoreOut } from '~/types/api'

const props = withDefaults(defineProps<{ scores: HorizonScoreOut[]; height?: number }>(), { height: 180 })

const max = computed(() => Math.max(1, ...props.scores.map((s) => (Number.isFinite(s.mae_s) ? s.mae_s : 0))))
// Three quiet guide lines at round values, so bar heights can be read against something.
const guides = computed(() => {
  const step = niceStep(max.value / 3)
  const out: number[] = []
  for (let v = step; v < max.value * 1.02; v += step) out.push(v)
  return out
})

function niceStep(raw: number): number {
  const p = 10 ** Math.floor(Math.log10(raw))
  const f = raw / p
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p
}

const active = ref<number | null>(null)
</script>

<template>
  <figure class="hc" :style="{ '--hc-h': `${height}px` }">
    <div class="hc__plot" role="list" aria-label="Mean absolute error by prediction horizon">
      <div v-for="g in guides" :key="g" class="hc__guide" :style="{ bottom: `${(g / max) * 100}%` }" aria-hidden="true">
        <span>{{ Math.round(g) }} s</span>
      </div>
      <div
        v-for="(s, i) in scores"
        :key="s.horizon_min_s"
        class="hc__col"
        role="listitem"
        tabindex="0"
        :aria-label="`${horizonLabel(s)}: ${fmtMae(s.mae_s)} mean absolute error over ${s.n.toLocaleString()} predictions`"
        @mouseenter="active = i"
        @mouseleave="active = null"
        @focus="active = i"
        @blur="active = null"
      >
        <span class="hc__v">{{ s.mae_s.toFixed(1) }}</span>
        <span class="hc__bar" :class="{ on: active === i }" :style="{ height: `${(s.mae_s / max) * 100}%` }" />
        <div v-if="active === i" class="ctip hc__tip" aria-hidden="true">
          <p class="ctip__title">{{ horizonLabel(s) }} ahead</p>
          <p class="ctip__row"><span class="n">MAE</span><span class="v">{{ fmtMae(s.mae_s) }}</span></p>
          <p v-if="s.rmse_s !== null" class="ctip__row"><span class="n">RMSE</span><span class="v">{{ fmtMae(s.rmse_s) }}</span></p>
          <p class="ctip__row"><span class="n">predictions</span><span class="v">{{ s.n.toLocaleString() }}</span></p>
        </div>
      </div>
    </div>
    <div class="hc__x" aria-hidden="true">
      <span v-for="s in scores" :key="s.horizon_min_s">{{ horizonLabel(s) }}</span>
    </div>
    <figcaption class="hc__cap">Mean absolute error in seconds, by how far ahead the prediction was made.</figcaption>
  </figure>
</template>

<style scoped>
.hc { margin: 0; }
.hc__plot {
  position: relative;
  height: var(--hc-h);
  display: grid;
  grid-auto-flow: column;
  grid-auto-columns: minmax(0, 1fr);
  gap: clamp(6px, 2vw, 18px);
  padding: 18px 0 0 34px;
  border-bottom: 1px solid var(--color-ref);
}
.hc__guide { position: absolute; left: 34px; right: 0; border-top: 1px dashed var(--color-grid); pointer-events: none; }
.hc__guide span { position: absolute; right: calc(100% + 6px); top: -7px; font-size: 9.5px; color: var(--color-dim); font-variant-numeric: tabular-nums; white-space: nowrap; }
.hc__col { position: relative; display: flex; flex-direction: column; justify-content: flex-end; align-items: stretch; min-width: 0; outline: none; }
.hc__col:focus-visible { box-shadow: 0 0 0 1px var(--color-accent); }
.hc__v { text-align: center; font-size: 10.5px; color: var(--color-bright); font-variant-numeric: tabular-nums; padding-bottom: 3px; }
.hc__bar {
  display: block; min-height: 1px; max-width: 56px; width: 100%; margin: 0 auto;
  background: color-mix(in oklab, var(--s-m1) 82%, transparent);
  transition: background-color 0.12s;
}
.hc__bar.on { background: var(--s-m1); }
.hc__tip { position: absolute; bottom: calc(100% + 4px); left: 50%; transform: translateX(-50%); z-index: 2; min-width: 150px; pointer-events: none; }
.hc__x {
  display: grid; grid-auto-flow: column; grid-auto-columns: minmax(0, 1fr);
  gap: clamp(6px, 2vw, 18px); padding: 5px 0 0 34px;
  font-size: 10px; color: var(--color-dim); text-align: center;
}
.hc__x span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.hc__cap { margin-top: 8px; font-size: 10px; color: var(--color-dim); }
</style>
