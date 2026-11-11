/**
 * Calls `fn` every `ms` while the tab is visible; pauses when it is hidden and
 * runs once immediately when it becomes visible again. Stops on unmount.
 * `fn` never overlaps itself: a slow request delays the next tick.
 */
export function useVisibleInterval(fn: () => unknown, ms: number, opts: { immediate?: boolean } = {}) {
  let timer: ReturnType<typeof setTimeout> | undefined
  let running = false
  let active = false

  async function tick() {
    if (!active || running) return
    running = true
    try {
      await fn()
    } catch {
      /* the caller surfaces its own errors; keep polling */
    } finally {
      running = false
      schedule()
    }
  }

  function schedule() {
    clearTimeout(timer)
    if (active && document.visibilityState === 'visible') timer = setTimeout(tick, ms)
  }

  function onVisibility() {
    if (document.visibilityState === 'visible') tick()
    else clearTimeout(timer)
  }

  onMounted(() => {
    active = true
    document.addEventListener('visibilitychange', onVisibility)
    if (opts.immediate ?? true) tick()
    else schedule()
  })

  onBeforeUnmount(() => {
    active = false
    clearTimeout(timer)
    document.removeEventListener('visibilitychange', onVisibility)
  })

  return { trigger: tick }
}
