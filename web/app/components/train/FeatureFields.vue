<script setup lang="ts">
// Builder section Features: the registry's features grouped by tag, with select all / none per group.
// When the dataset is a live frame, only the features it holds can be chosen.
import type { NamedOption } from '~/types/api'

const props = defineProps<{
  all: readonly NamedOption[]
  availability: FeatureAvailability | null
  readonly: boolean
  errors: readonly string[]
}>()
const selected = defineModel<string[]>({ required: true })

const allGroups = computed(() => groupFeatures(props.all, selected.value))
// On a live frame the features it lacks are tucked away (they cannot be chosen anyway); a chosen
// one that it lacks stays visible so it can be unticked. "Show" brings the rest back, dimmed.
const showOff = ref(false)
const shown = (g: FeatureGroup) => (!props.availability || showOff.value ? g.features : g.features.filter((f) => has(f.name) || chosen.value.has(f.name)))
const groups = computed(() => allGroups.value.filter((g) => shown(g).length))
const hiddenCount = computed(() => (props.availability ? props.all.filter((f) => !has(f.name) && !chosen.value.has(f.name)).length : 0))
const chosen = computed(() => new Set(selected.value))
const has = (name: string) => !props.availability || props.availability.names.has(name)
const usable = (g: FeatureGroup) => g.features.filter((f) => has(f.name))
const countIn = (g: FeatureGroup) => g.features.filter((f) => chosen.value.has(f.name)).length
const stray = computed(() => unavailableFeatures(selected.value, props.availability))

function toggle(name: string) {
  selected.value = chosen.value.has(name) ? selected.value.filter((n) => n !== name) : [...selected.value, name]
}
function setGroup(g: FeatureGroup, on: boolean) {
  const names = new Set(g.features.map((f) => f.name))
  const rest = selected.value.filter((n) => !names.has(n))
  const add = usable(g).map((f) => f.name).filter((n) => !chosen.value.has(n))
  selected.value = on ? [...selected.value, ...add] : rest
}
function dropUnavailable() {
  selected.value = selected.value.filter((n) => has(n))
}
const reason = (f: NamedOption) =>
  has(f.name) ? f.description || undefined : `Not in live frame ${props.availability?.dataset}. ${f.description}`.trim()
</script>

<template>
  <section class="panel" aria-labelledby="bf-feat">
    <div class="panel-header">
      <h2 id="bf-feat" class="micro-label">Features</h2>
      <span class="ff__count">{{ selected.length }} selected</span>
    </div>
    <div class="bf__body">
      <p v-if="errors.length" class="bf__err" role="alert">{{ errors.map(plainProblem).join(' ') }}</p>
      <p v-if="availability" class="bf__note">
        Live frame <b class="ff__ds">{{ availability.dataset }}</b> holds {{ availability.names.size }} features, and only those can be chosen.
        <template v-if="!selected.length"> Leave the list empty to train on all of them.</template>
      </p>
      <p v-if="stray.length" class="ff__stray" role="status">
        <span>{{ stray.length }} selected {{ stray.length === 1 ? 'feature is' : 'features are' }} not in this frame: {{ stray.join(', ') }}.</span>
        <button v-if="!readonly" type="button" class="ff__link" @click="dropUnavailable">remove {{ stray.length === 1 ? 'it' : 'them' }}</button>
      </p>
      <p v-if="!all.length && !selected.length" class="bf__note">The server lists no features.</p>
      <p v-if="availability && (hiddenCount || showOff)" class="bf__note">
        <button type="button" class="ff__link" :aria-expanded="showOff" @click="showOff = !showOff">
          {{ showOff ? 'Hide the features this frame lacks' : `Show the ${hiddenCount} features this frame lacks` }}
        </button>
      </p>
      <fieldset v-for="g in groups" :key="g.tag" class="ff__group">
        <legend class="ff__legend">
          <span class="micro-label">{{ g.tag }}</span>
          <span class="ff__n">{{ countIn(g) }} of {{ usable(g).length }}</span>
          <template v-if="!readonly">
            <button type="button" class="ff__link" :disabled="!usable(g).length" @click="setGroup(g, true)">all</button>
            <button type="button" class="ff__link" @click="setGroup(g, false)">none</button>
          </template>
        </legend>
        <div class="ff__list">
          <label
            v-for="f in shown(g)"
            :key="f.name"
            class="ff__item"
            :class="{ 'ff__item--off': !has(f.name), 'ff__item--stray': !has(f.name) && chosen.has(f.name) }"
            :title="reason(f)"
          >
            <input type="checkbox" class="ff__box" :checked="chosen.has(f.name)" :disabled="readonly || (!has(f.name) && !chosen.has(f.name))" @change="toggle(f.name)">
            <span>{{ f.name }}</span>
            <span v-if="!has(f.name)" class="sr-only">, not in this live frame</span>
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
.ff__link:focus-visible, .ff__item:has(.ff__box:focus-visible) { outline: 1px solid var(--color-accent); outline-offset: 2px; }
.ff__link:hover { text-decoration: underline; text-underline-offset: 3px; }
.ff__list { display: grid; grid-template-columns: repeat(auto-fill, minmax(11rem, 1fr)); gap: 4px 12px; }
.ff__item { display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--color-main); cursor: pointer; min-width: 0; overflow-wrap: anywhere; }
.ff__box { accent-color: var(--color-accent); flex: none; }
.ff__link:disabled { color: var(--color-dim); text-decoration: none; cursor: default; }
.ff__item--off { color: var(--color-dim); opacity: 0.5; cursor: not-allowed; }
.ff__item--stray { color: var(--color-err); opacity: 1; cursor: pointer; }
.ff__ds { color: var(--color-bright); font-weight: 600; }
.ff__stray { display: flex; flex-wrap: wrap; gap: 4px 12px; font-size: 11px; line-height: 1.6; color: var(--color-main); border-left: 2px solid var(--color-warn); padding: 2px 10px; overflow-wrap: anywhere; }
</style>
