// WCAG 2.1.4: single-key shortcuts (`g d`, `?`) can be switched off. The choice is a
// per-browser convenience, so it lives in localStorage and falls back to "on".
const KEY = 'stoptimes.shortcuts'

export function useShortcutsEnabled() {
  const enabled = useState<boolean>('shortcuts-enabled', () => true)

  onMounted(() => {
    try {
      if (localStorage.getItem(KEY) === 'off') enabled.value = false
    } catch {
      /* storage blocked: stay on */
    }
  })

  function set(value: boolean) {
    enabled.value = value
    try {
      localStorage.setItem(KEY, value ? 'on' : 'off')
    } catch {
      /* storage blocked: applies to this tab only */
    }
  }

  return { enabled, set }
}
