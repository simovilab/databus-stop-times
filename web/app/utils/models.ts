// Presentation helpers for the Models section. Pure functions; no Vue.
import type { HorizonScoreOut, ModelSummary, Pin, PinRef } from '~/types/api'

export type PinKind = 'global' | 'route' | 'route-dir' | 'trip'

export const PIN_KINDS: ReadonlyArray<{ value: PinKind; label: string; hint: string }> = [
  { value: 'global', label: 'Global', hint: 'Every trip of the source' },
  { value: 'route', label: 'Route', hint: 'One route, both directions' },
  { value: 'route-dir', label: 'Route and direction', hint: 'One route, one direction' },
  { value: 'trip', label: 'Trip', hint: 'One trip' }
]

/** The pin key the API expects, or null while the id inputs are incomplete. */
export function buildPinKey(kind: PinKind, routeId: string, direction: '0' | '1', tripId: string): string | null {
  const route = routeId.trim()
  const trip = tripId.trim()
  if (kind === 'global') return 'global'
  if (kind === 'route') return route && !/[/\s]/.test(route) ? `route:${route}` : null
  if (kind === 'route-dir') return route && !/[/\s]/.test(route) ? `route:${route}/${direction}` : null
  return trip && !/\s/.test(trip) ? `trip:${trip}` : null
}

/** A pin key in words: "route 12, direction 0". */
export function describePin(pin: string): string {
  if (pin === 'global') return 'every trip'
  const rd = pin.match(/^route:([^/]+)\/([01])$/)
  if (rd) return `route ${rd[1]}, direction ${rd[2]}`
  const r = pin.match(/^route:(.+)$/)
  if (r) return `route ${r[1]}`
  const t = pin.match(/^trip:(.+)$/)
  if (t) return `trip ${t[1]}`
  return pin
}

export function pinRefLabel(ref: PinRef): string {
  return `${ref.source} · ${ref.pin}`
}

/** "52.1 s", or an em dash. One decimal: the registry stores seconds. */
export function fmtMae(v: number | null | undefined): string {
  return typeof v === 'number' && Number.isFinite(v) ? `${v.toFixed(1)} s` : '—'
}

function fmtHorizonEdge(s: number): string {
  if (s === 0) return '0'
  return s % 60 === 0 ? `${s / 60} min` : `${s} s`
}

/** "0–1 min", "1–5 min", "30 s – 1 min", "10 min +": the horizon bucket in the reader's units. */
export function horizonLabel(h: Pick<HorizonScoreOut, 'horizon_min_s' | 'horizon_max_s'>): string {
  const lo = h.horizon_min_s
  const hi = h.horizon_max_s
  if (hi === null || hi === undefined) return `${fmtHorizonEdge(lo)} +`
  if (hi % 60 === 0 && lo % 60 === 0) return `${lo / 60}–${hi / 60} min`
  if (hi % 60 !== 0 && lo % 60 !== 0) return `${lo}–${hi} s`
  return `${fmtHorizonEdge(lo)} – ${fmtHorizonEdge(hi)}`
}

/** The scope in words: "global", "route 12, 14". */
export function scopeLabel(m: Pick<ModelSummary, 'scope' | 'routes'>): string {
  if (!m.routes.length) return m.scope
  const shown = m.routes.slice(0, 3).join(', ')
  return `${m.scope} · ${shown}${m.routes.length > 3 ? ` +${m.routes.length - 3}` : ''}`
}

/** Pins grouped by artifact id, from a PinList, for "current artifact" lookups. */
export function currentArtifact(pins: readonly Pin[], source: string, pin: string): string | null {
  return pins.find((p) => p.source === source && p.pin === pin)?.artifact_id ?? null
}

export function shortSha(sha: unknown): string {
  return typeof sha === 'string' && sha ? sha.slice(0, 10) : '—'
}

/** A loosely typed value (from data/provenance/params) as one line of text. */
export function fmtValue(v: unknown): string {
  if (v === null || v === undefined || v === '') return '—'
  if (typeof v === 'number') return Number.isInteger(v) ? v.toLocaleString() : String(v)
  if (typeof v === 'string' || typeof v === 'boolean') return String(v)
  if (Array.isArray(v) && v.every((x) => typeof x !== 'object')) return v.join(', ') || '—'
  return JSON.stringify(v)
}
