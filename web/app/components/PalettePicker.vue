<script setup lang="ts">
// PalettePicker – the header control for choosing the UI palette. Each option
// is drawn in its own palette (the swatch carries data-palette), so what you
// see in the list is exactly what the app will look like.

import type { Palette } from '~/utils/palettes'

const { id, current, palettes, set, hydrate } = usePalette()

onMounted(hydrate)

const groups = computed(() => [
  { label: 'Dark', items: palettes.filter((p) => p.mode === 'dark') },
  { label: 'Light', items: palettes.filter((p) => p.mode === 'light') },
])

// A small, fixed sample: three error-vs-horizon curves, like the run page.
const SAMPLE: ReadonlyArray<{ color: string; d: string }> = [
  { color: 'var(--s-base-1)', d: 'M2 26 C 20 22, 34 14, 54 8 S 82 3, 90 2' },
  { color: 'var(--s-incumbent)', d: 'M2 30 C 22 27, 38 21, 56 16 S 80 10, 90 8' },
  { color: 'var(--s-m1)', d: 'M2 32 C 24 30, 40 27, 58 24 S 80 20, 90 19' },
]

function choose(p: Palette, close: () => void) {
  set(p.id)
  close()
}
</script>

<template>
  <UPopover :content="{ side: 'bottom', align: 'end', sideOffset: 6 }" :ui="{ content: 'pal-pop' }">
    <button type="button" class="pal-trigger" :aria-label="`Palette: ${current.name}. Change palette`">
      <span class="pal-dots" aria-hidden="true">
        <i style="background: var(--color-accent)" />
        <i style="background: var(--s-incumbent)" />
        <i style="background: var(--s-m1)" />
      </span>
      <span class="micro-label">{{ current.name }}</span>
    </button>

    <template #content="{ close }">
      <div class="pal-head">
        <span class="micro-label">Palette</span>
        <span class="text-[10px] text-dim">applies to every chart · saved in this browser</span>
      </div>
      <div class="pal-groups">
        <div v-for="g in groups" :key="g.label" role="group" :aria-label="`${g.label} palettes`" class="pal-group">
          <span class="pal-group__label">{{ g.label }}</span>
          <button
            v-for="p in g.items"
            :key="p.id"
            type="button"
            :aria-pressed="p.id === id"
            class="pal-opt"
            :class="{ on: p.id === id }"
            @click="choose(p, close)"
          >
            <span class="pal-swatch" :data-palette="p.id" aria-hidden="true">
              <span class="pal-swatch__panel">
                <svg viewBox="0 0 92 34" preserveAspectRatio="none">
                  <line x1="0" y1="11" x2="92" y2="11" stroke="var(--color-grid)" stroke-width="1" />
                  <line x1="0" y1="23" x2="92" y2="23" stroke="var(--color-grid)" stroke-width="1" />
                  <path v-for="s in SAMPLE" :key="s.color" :d="s.d" :stroke="s.color" stroke-width="1.6" fill="none" />
                </svg>
                <span class="pal-swatch__rule" />
              </span>
            </span>
            <span class="pal-opt__text">
              <span class="pal-opt__name">
                {{ p.name }}
                <UIcon v-if="p.id === id" name="i-lucide-check" class="size-3 text-accent" aria-hidden="true" />
              </span>
              <span class="pal-opt__tag">{{ p.tagline }}</span>
            </span>
          </button>
        </div>
      </div>
    </template>
  </UPopover>
</template>

<style scoped>
.pal-trigger {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  height: 24px;
  padding: 0 8px;
  border: 1px solid transparent;
  color: var(--color-dim);
  transition: border-color 0.15s, color 0.15s;
}
.pal-trigger:hover,
.pal-trigger[data-state='open'] {
  border-color: var(--color-line);
  color: var(--color-main);
}
.pal-trigger:focus-visible { outline: 1px solid var(--color-accent); outline-offset: 1px; }
.pal-dots { display: inline-flex; gap: 2px; }
.pal-dots i { display: block; width: 5px; height: 10px; }

.pal-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  padding: 10px 12px 8px;
  border-bottom: 1px solid var(--color-line);
}
.pal-groups {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1px;
  background: var(--color-line);
}
@media (max-width: 560px) { .pal-groups { grid-template-columns: 1fr; } }
.pal-group { display: flex; flex-direction: column; background: var(--color-panel); padding: 8px 6px 6px; }
.pal-group__label {
  font-size: 9px;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--color-dim);
  padding: 0 6px 6px;
}

.pal-opt {
  display: grid;
  grid-template-columns: 96px 1fr;
  gap: 10px;
  align-items: center;
  padding: 6px;
  text-align: left;
  border: 1px solid transparent;
  transition: background-color 0.15s, border-color 0.15s;
}
.pal-opt:hover { background: var(--color-raise); }
.pal-opt.on { border-color: color-mix(in oklab, var(--color-accent) 55%, transparent); background: var(--color-accent-dim); }
.pal-opt.on .pal-opt__tag { color: var(--color-main); }
.pal-opt:focus-visible { outline: 1px solid var(--color-accent); outline-offset: -1px; }

/* The swatch is a miniature of the palette itself: page, panel, curves, accent rule. */
.pal-swatch {
  display: block;
  padding: 5px;
  background: var(--color-void);
  border: 1px solid var(--color-line);
}
.pal-swatch__panel {
  position: relative;
  display: block;
  height: 40px;
  background: var(--color-panel);
  border: 1px solid var(--color-hair);
}
.pal-swatch__panel svg { position: absolute; inset: 2px 2px 5px; width: calc(100% - 4px); height: calc(100% - 7px); }
.pal-swatch__rule { position: absolute; left: 0; bottom: 0; width: 34%; height: 2px; background: var(--color-accent); }

.pal-opt__text { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.pal-opt__name { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--color-bright); }
.pal-opt__tag { font-size: 10px; line-height: 1.4; color: var(--color-dim); }
</style>

<style>
/* Popover shell (teleported, so not scoped). */
.pal-pop {
  width: min(560px, calc(100vw - 24px));
  background: var(--color-panel);
  border: 1px solid var(--tip-border);
  box-shadow: var(--shadow-pop);
  --tw-ring-shadow: 0 0 #0000;
}
</style>
