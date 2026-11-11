/** A clock that ticks every `ms` while the tab is visible (for live durations). */
export function useNow(ms = 1000) {
  const now = ref(Date.now())
  useVisibleInterval(() => {
    now.value = Date.now()
  }, ms)
  return now
}
