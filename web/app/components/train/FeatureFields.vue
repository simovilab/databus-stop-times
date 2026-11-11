<script setup lang="ts">
// Builder section Features: the registry's features grouped by tag, with select all / none per group.
import type { NamedOption } from '~/types/api'

const props = defineProps<{ all: readonly NamedOption[]; readonly: boolean; errors: readonly string[] }>()
const selected = defineModel<string[]>({ required: true })

const groups = computed(() => groupFeatures(props.all, selected.value))
const chosen = computed(() => new Set(selected.value))
const countIn = (g: FeatureGroup) => g.features.filter((f) => chosen.value.has(f.name)).length

function toggle(name: string) {
  selected.value = chosen.value.has(name) ? selected.value.filter((n) => n !== name) : [...selected.value, name]
}
function setGroup(g: FeatureGroup, on: boolean) {
  const names = new Set(g.features.map((f) => f.name))
  const rest = selected.value.filter((n) => !names.has(n))
  const keep = selected.value.filter((n) => names.has(n))
  const add = g.features.map((f) => f.name).filter((n) => !keep.includes(n))
  selected.value = on ? [...selected.value, ...add] : rest
}
</script>

<template>
  <section class="panel" aria-labelledby="bf-feat">
    <div class="panel-header">
      <h2 id="bf-feat" class="micro-label">Features</h2>
      <span class="ff__count">{{ selected.length }} selected</span>
    </div>
    <div class="bf__body">
      <p v-if="errors.length" class="bf__err" role="alert">{{ errors.join('; ') }}</p>
      <p v-if="!all.length && !selected.length" class="bf__note">The server lists no features.</p>
      <fieldset v-for="g in groups" :key="g.tag" class="ff__group">
        <legend class="ff__legend">
          <span class="micro-label">{{ g.tag }}</span>
          <span class="ff__n">{{ countIn(g) }} of {{ g.features.length }}</span>
          <template v-if="!readonly">
            <button type="button" class="ff__link" @click="setGroup(g, true)">all</button>
            <button type="button" class="ff__link" @click="setGroup(g, false)">none</button>
          </template>
        </legend>
        <div class="ff__list">
          <label v-for="f in g.features" :key="f.name" class="ff__item" :title="f.description || undefined">
            <input type="checkbox" class="ff__box" :checked="chosen.has(f.name)" :disabled="readonly" @change="toggle(f.name)">
            <span>{{ f.name }}</span>
          </label>
        </div>
      </fieldset>
    </div>
  </section>
</template>

<style scoped>
.ff__count { font-size: 11px; color: var(--color-main); }
.ff__group { border: 0; padding: 0; margin: 0; min-width: 0; }
.ff__legend { display: flex; align-items: baseline; gap: 10px; padding: 0 0 6px; width: 100%; }
.ff__n { font-size: 10px; color: var(--color-dim); margin-right: auto; }
.ff__link { font-size: 11px; color: var(--color-accent); }
.ff__link:hover { text-decoration: underline; text-underline-offset: 3px; }
.ff__list { display: grid; grid-template-columns: repeat(auto-fill, minmax(11rem, 1fr)); gap: 4px 12px; }
.ff__item { display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--color-main); cursor: pointer; min-width: 0; overflow-wrap: anywhere; }
.ff__box { accent-color: var(--color-accent); flex: none; }
</style>
