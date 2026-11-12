<script setup lang="ts">
// The Studio shell: six sections, job indicator, palette, API status, keys.
const router = useRouter()
const keysOpen = ref(false)

// After a route change keyboard and screen-reader users land on the new page, not on
// the link they pressed: focus moves to <main> (the first load keeps the browser default).
const mainEl = useTemplateRef<HTMLElement>('main')
router.afterEach((to, from) => {
  if (to.path === from.path || from.matched.length === 0) return
  nextTick(() => mainEl.value?.focus({ preventScroll: true }))
})

const { locked, load } = useSession()
onMounted(load)

const { refresh: refreshActive } = useActiveJobs()
useVisibleInterval(() => (locked.value ? undefined : refreshActive()), 4000)

const { enabled: shortcutsOn } = useShortcutsEnabled()
const whenOn = (fn: () => void) => () => {
  if (shortcutsOn.value) fn()
}

const jumps = Object.fromEntries(
  SECTIONS.map((s) => [`g-${s.key}`, whenOn(() => router.push(s.to))])
)

defineShortcuts({
  ...jumps,
  'shift_?': whenOn(() => (keysOpen.value = !keysOpen.value)),
  '?': whenOn(() => (keysOpen.value = !keysOpen.value))
})
</script>

<template>
  <LazyShellSignIn v-if="locked" />
  <div v-else class="min-h-screen bg-void text-main">
    <a href="#main" class="skip-link">Skip to content</a>
    <header class="shell-head">
      <NuxtLink to="/" class="shell-brand" aria-label="stoptimes studio, overview">
        stoptimes<span class="text-dim">://</span>studio
      </NuxtLink>
      <ShellSectionNav class="shell-nav" />
      <div class="shell-status">
        <ShellJobsIndicator />
        <ShellSessionBadge />
        <span class="w-px h-4 bg-line" aria-hidden="true" />
        <PalettePicker />
        <span class="w-px h-4 bg-line hidden sm:block" aria-hidden="true" />
        <span class="hidden sm:inline-flex"><ShellApiStatus /></span>
        <button type="button" class="shell-keys" aria-label="Keyboard shortcuts" @click="keysOpen = true">?</button>
      </div>
    </header>

    <main id="main" ref="main" class="w-full" tabindex="-1">
      <slot />
    </main>

    <LazyShellKeysHelp v-if="keysOpen" v-model:open="keysOpen" />
  </div>
</template>

<style scoped>
.shell-head {
  position: sticky;
  top: 0;
  z-index: 10;
  display: flex;
  align-items: center;
  height: 40px;
  padding-left: 12px;
  gap: 16px;
  border-bottom: 1px solid var(--color-line);
  background: var(--color-panel);
}
.shell-brand {
  flex: none;
  color: var(--color-bright);
  font-weight: 700;
  font-size: 13px;
  letter-spacing: 0.04em;
  display: inline-flex;
  align-items: center;
  min-height: 24px;
}
.shell-nav { align-self: stretch; min-width: 0; }
.shell-status {
  margin-left: auto;
  display: flex;
  align-items: center;
  gap: 8px;
  padding-right: 8px;
  font-size: 11px;
  color: var(--color-dim);
  flex: none;
}
.shell-keys {
  width: 24px;
  height: 24px;
  border: 1px solid var(--color-line);
  color: var(--color-dim);
  font-size: 11px;
}
.shell-keys:hover { color: var(--color-main); border-color: var(--color-ref); }

/* Below md the bar wraps: brand and status on top, the sections underneath. */
@media (max-width: 767px) {
  .shell-head { flex-wrap: wrap; height: auto; row-gap: 0; padding-left: 0; }
  .shell-brand { padding-left: 12px; height: 32px; display: flex; align-items: center; }
  .shell-nav { order: 3; width: 100%; height: 40px; border-top: 1px solid var(--color-line); }
}

.skip-link {
  position: absolute;
  left: 8px;
  top: -40px;
  z-index: 20;
  padding: 6px 10px;
  background: var(--color-panel);
  border: 1px solid var(--color-accent);
  color: var(--color-bright);
  font-size: 11px;
}
.skip-link:focus, .skip-link:focus-visible { top: 8px; }
main:focus { outline: none; }
</style>
