<script setup lang="ts">
// The exact command a job runs, one option per line, with a copy button.
// "Anything the UI does can be reproduced by hand" (docs/UI_DESIGN.md §2).
const props = defineProps<{ argv: readonly string[] }>()

const lines = computed(() => commandLines(props.argv))
const copied = ref(false)
let reset: ReturnType<typeof setTimeout> | undefined

async function copy() {
  try {
    await navigator.clipboard.writeText(commandText(props.argv))
    copied.value = true
    clearTimeout(reset)
    reset = setTimeout(() => (copied.value = false), 1600)
  } catch {
    copied.value = false
  }
}
onBeforeUnmount(() => clearTimeout(reset))
</script>

<template>
  <section class="cmd" aria-label="Command line">
    <div class="cmd__head">
      <span class="micro-label">Command</span>
      <button type="button" class="cmd__copy" @click="copy">
        <UIcon :name="copied ? 'i-lucide-check' : 'i-lucide-copy'" class="size-3" aria-hidden="true" />
        {{ copied ? 'Copied' : 'Copy' }}
      </button>
      <span class="sr-only" role="status">{{ copied ? 'Command copied to the clipboard' : '' }}</span>
    </div>
    <pre class="cmd__body"><code><span v-for="(l, i) in lines" :key="i" class="cmd__line" :class="{ cont: i > 0 }"><span class="cmd__gut" aria-hidden="true">{{ i === 0 ? '$' : '' }}</span><span class="cmd__txt">{{ l }}<span v-if="i < lines.length - 1" class="cmd__cont"> \</span></span></span></code></pre>
  </section>
</template>

<style scoped>
.cmd { border: 1px solid var(--color-line); background: var(--color-void); }
.cmd__head {
  display: flex; align-items: center; justify-content: space-between;
  padding: 5px 6px 5px 10px; border-bottom: 1px solid var(--color-hair);
}
.cmd__copy {
  display: inline-flex; align-items: center; gap: 5px;
  font-size: 10px; letter-spacing: 0.06em; color: var(--color-dim);
  padding: 2px 6px; border: 1px solid transparent;
}
.cmd__copy:hover { color: var(--color-main); border-color: var(--color-line); }
.cmd__body {
  margin: 0; padding: 8px 10px 10px; overflow-x: auto;
  font-size: 11px; line-height: 1.75; color: var(--color-main);
}
.cmd__line { display: flex; }
.cmd__gut { flex: none; width: 2ch; color: var(--color-accent); user-select: none; }
.cmd__txt { min-width: 0; white-space: pre-wrap; word-break: break-all; }
.cmd__line.cont .cmd__txt { padding-left: 2ch; }
.cmd__cont { color: var(--color-dim); }
</style>
