// The active palette. The head script in nuxt.config applies the saved choice
// before first paint; this composable reads it back on mount and switches it,
// keeping Nuxt UI's colour mode (dark/light class) in step.

import { DEFAULT_PALETTE, PALETTES, PALETTE_STORAGE_KEY, findPalette, type Palette } from '~/utils/palettes'

type ViewTransitionDoc = Document & { startViewTransition?: (cb: () => void) => unknown }

export function usePalette() {
  const id = useState<string>('palette', () => DEFAULT_PALETTE)
  const colorMode = useColorMode()
  const current = computed<Palette>(() => findPalette(id.value) ?? PALETTES[0]!)

  function applyToDocument(p: Palette) {
    const root = document.documentElement
    root.dataset.palette = p.id
    root.classList.toggle('dark', p.mode === 'dark')
    root.classList.toggle('light', p.mode === 'light')
    colorMode.preference = p.mode
    id.value = p.id
  }

  function set(next: string) {
    const p = findPalette(next)
    if (!p || p.id === id.value) return
    try {
      localStorage.setItem(PALETTE_STORAGE_KEY, p.id)
    } catch {
      // Storage blocked (private window): the choice lasts for this tab only.
    }
    const doc = document as ViewTransitionDoc
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    if (doc.startViewTransition && !still) doc.startViewTransition(() => applyToDocument(p))
    else applyToDocument(p)
  }

  /** Adopt whatever the head script applied (call once, on mount). */
  function hydrate() {
    const p = findPalette(document.documentElement.dataset.palette) ?? current.value
    applyToDocument(p)
  }

  return { id, current, palettes: PALETTES, set, hydrate }
}
