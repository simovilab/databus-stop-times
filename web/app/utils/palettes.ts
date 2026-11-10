// The palettes the UI can wear. The colour values live in assets/css/main.css
// (one `[data-palette]` block each); this list is the registry the picker and
// the pre-paint head script read. Keep the ids in sync with the CSS blocks.

export type PaletteMode = 'dark' | 'light'

export interface Palette {
  id: string
  name: string
  mode: PaletteMode
  tagline: string
}

export const PALETTES: readonly Palette[] = [
  { id: 'signal', name: 'Signal', mode: 'dark', tagline: 'Phosphor green on green-black. The console default.' },
  { id: 'graphite', name: 'Graphite', mode: 'dark', tagline: 'Neutral carbon, bone highlights. Nothing competes with the data.' },
  { id: 'nocturne', name: 'Nocturne', mode: 'dark', tagline: 'Ink-blue night shift with ice highlights.' },
  { id: 'sage', name: 'Sage', mode: 'light', tagline: 'Signal in daylight: green ink on pale sage.' },
  { id: 'paper', name: 'Paper', mode: 'light', tagline: 'Printed timetable stock in sepia ink.' },
  { id: 'porcelain', name: 'Porcelain', mode: 'light', tagline: 'Cool white and cobalt. Crisp on a projector.' },
]

export const DEFAULT_PALETTE = 'signal'
export const PALETTE_STORAGE_KEY = 'stoptimes-val:palette'

export function findPalette(id: string | null | undefined): Palette | undefined {
  return PALETTES.find((p) => p.id === id)
}
