<script setup lang="ts">
// A job's log, windowed: only the rows in view (plus a margin) are in the DOM,
// so 50k+ lines scroll as fast as 50. Follows the tail while the reader is at
// the bottom; scrolling up holds the position and offers "jump to latest".
import type { LogLines } from '~/utils/logLines'

const props = defineProps<{
  lines: LogLines
  /** Bumps whenever `lines` changes. */
  version: number
  live: boolean
}>()

const ROW = 18 // px; fixed row height is what makes windowing cheap
const OVERSCAN = 30

const box = ref<HTMLElement | null>(null)
const scrollTop = ref(0)
const viewH = ref(400)
const following = ref(true)
const benchVersion = ref(0) // dev-only synthetic load, see below
const count = ref(0)
const unseen = ref(0)

const gutterCh = computed(() => Math.max(3, String(count.value).length))
const first = computed(() => Math.max(0, Math.floor(scrollTop.value / ROW) - OVERSCAN))
const last = computed(() => Math.min(count.value, Math.ceil((scrollTop.value + viewH.value) / ROW) + OVERSCAN))
const rows = computed(() => {
  void props.version
  void benchVersion.value
  const out: { n: number; text: string }[] = []
  for (let i = first.value; i < last.value; i++) out.push({ n: i + 1, text: props.lines.line(i) })
  return out
})

function atBottom(el: HTMLElement): boolean {
  return el.scrollTop + el.clientHeight >= el.scrollHeight - ROW * 1.5
}

let raf = 0
function onScroll() {
  if (raf) return
  raf = requestAnimationFrame(() => {
    raf = 0
    const el = box.value
    if (!el) return
    scrollTop.value = el.scrollTop
    following.value = atBottom(el)
    if (following.value) unseen.value = 0
  })
}

function toBottom() {
  const el = box.value
  if (!el) return
  el.scrollTop = el.scrollHeight
  scrollTop.value = el.scrollTop
}

function jumpToLatest() {
  following.value = true
  unseen.value = 0
  nextTick(toBottom)
}

function sync() {
  const next = props.lines.count
  if (!following.value && next > count.value) unseen.value += next - count.value
  count.value = next
  if (following.value) nextTick(toBottom)
}

watch(() => [props.version, benchVersion.value], sync)

let ro: ResizeObserver | undefined
onMounted(() => {
  sync()
  if (box.value) {
    ro = new ResizeObserver(() => {
      viewH.value = box.value?.clientHeight ?? viewH.value
      if (following.value) toBottom()
    })
    ro.observe(box.value)
  }
  // Dev only (stripped from production builds): window.__logBench(50000)
  // appends synthetic lines to this pane to check scrolling under load.
  if (import.meta.dev) {
    ;(window as unknown as Record<string, unknown>).__logBench = (n = 50000) => {
      const t0 = performance.now()
      let chunk = ''
      for (let i = 0; i < n; i++) {
        chunk += `${new Date().toISOString()} INFO bench line ${i} ${'·'.repeat(i % 40)}\n`
        if (i % 1000 === 999) {
          props.lines.append(chunk.slice(0, 37)) // split mid-line on purpose
          props.lines.append(chunk.slice(37))
          chunk = ''
        }
      }
      props.lines.append(chunk)
      benchVersion.value++
      return `${n} lines appended in ${(performance.now() - t0).toFixed(0)} ms`
    }
  }
})
onBeforeUnmount(() => {
  ro?.disconnect()
  cancelAnimationFrame(raf)
})

async function copyAll() {
  try {
    await navigator.clipboard.writeText(props.lines.text())
  } catch {
    /* clipboard refused; nothing to do */
  }
}
</script>

<template>
  <section class="log" aria-label="Log">
    <div class="log__head">
      <span class="micro-label">Log</span>
      <span class="log__meta">
        <template v-if="live"><span class="status-led live" aria-hidden="true" /> following</template>
        <template v-else>{{ count.toLocaleString() }} {{ count === 1 ? 'line' : 'lines' }}</template>
      </span>
      <button type="button" class="log__btn" :disabled="count === 0" @click="copyAll">
        <UIcon name="i-lucide-copy" class="size-3" aria-hidden="true" /> Copy
      </button>
    </div>
    <div
      ref="box"
      class="log__box"
      tabindex="0"
      role="log"
      aria-live="off"
      :aria-label="`Job log, ${count} lines`"
      @scroll.passive="onScroll"
    >
      <div v-if="count === 0" class="log__empty">{{ live ? 'Waiting for output…' : 'This job wrote no output.' }}</div>
      <div v-else class="log__spacer" :style="{ height: `${count * ROW}px` }">
        <div class="log__rows" :style="{ transform: `translateY(${first * ROW}px)`, '--gut': `${gutterCh}ch` }">
          <div v-for="r in rows" :key="r.n" class="log__row">
            <span class="log__n" aria-hidden="true">{{ r.n }}</span><span class="log__t">{{ r.text }}</span>
          </div>
        </div>
      </div>
    </div>
    <button v-if="!following && count > 0" type="button" class="log__jump" @click="jumpToLatest">
      <UIcon name="i-lucide-arrow-down" class="size-3" aria-hidden="true" />
      {{ unseen > 0 ? `${unseen.toLocaleString()} new ${unseen === 1 ? 'line' : 'lines'}` : 'Jump to latest' }}
    </button>
  </section>
</template>

<style scoped>
.log { position: relative; display: flex; flex-direction: column; min-height: 0; height: 100%; border: 1px solid var(--color-line); background: var(--color-void); }
.log__head { display: flex; align-items: center; gap: 12px; padding: 5px 6px 5px 10px; border-bottom: 1px solid var(--color-hair); background: var(--color-panel); }
.log__meta { display: inline-flex; align-items: center; gap: 6px; font-size: 10px; color: var(--color-dim); margin-right: auto; }
.log__btn { min-height: 24px; display: inline-flex; align-items: center; gap: 5px; font-size: 10px; color: var(--color-dim); padding: 2px 6px; border: 1px solid transparent; }
.log__btn:hover:not(:disabled) { color: var(--color-main); border-color: var(--color-line); }
.log__btn:disabled { opacity: 0.4; }
.log__box { flex: 1; min-height: 0; overflow: auto; overscroll-behavior: contain; font-size: 11px; contain: strict; }
.log__spacer { width: max-content; min-width: 100%; }
/* In flow (so long lines widen the scroll area), moved by transform (so it costs no layout). */
.log__rows { width: max-content; min-width: 100%; will-change: transform; }
.log__row { display: flex; height: 18px; line-height: 18px; white-space: pre; }
.log__row:hover { background: var(--color-panel); }
.log__n { flex: none; width: calc(var(--gut) + 2ch); padding-right: 1.2ch; text-align: right; color: var(--color-ref); user-select: none; border-right: 1px solid var(--color-hair); margin-right: 1.2ch; }
.log__t { color: var(--color-main); padding-right: 2ch; }
.log__empty { padding: 14px 12px; font-size: 11px; color: var(--color-dim); }
.log__jump {
  position: absolute; right: 14px; bottom: 12px;
  display: inline-flex; align-items: center; gap: 6px;
  padding: 4px 10px; font-size: 11px;
  background: var(--color-panel); color: var(--color-bright);
  border: 1px solid var(--color-accent); box-shadow: var(--shadow-pop);
}
</style>
