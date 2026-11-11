// The six Studio sections (docs/UI_DESIGN.md §6), in navigation order.
// `key` is the second key of the `g <key>` jump.

export interface Section {
  to: string
  label: string
  key: string
}

export const SECTIONS: readonly Section[] = [
  { to: '/', label: 'Overview', key: 'o' },
  { to: '/data', label: 'Data', key: 'd' },
  { to: '/train', label: 'Train', key: 't' },
  { to: '/models', label: 'Models', key: 'm' },
  { to: '/validate', label: 'Validate', key: 'v' },
  { to: '/jobs', label: 'Jobs', key: 'j' }
]
