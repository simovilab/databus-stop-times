// Pure helpers for the Data screens. No Vue.
import type { DatasetSummary, DayCount, SeverityName, RecorderSummary } from '~/types/api'
import type { Tone } from '~/utils/jobs'

export function fmtInt(n: number | null | undefined): string {
  return typeof n === 'number' ? n.toLocaleString() : '—'
}

export function fmtShare(v: number | null | undefined): string {
  return typeof v === 'number' ? `${(v * 100).toFixed(v >= 0.995 || v === 0 ? 0 : 1)}%` : '—'
}

export function fmtBytes(n: number): string {
  if (n < 1024) return `${n} B`
  const units = ['KB', 'MB', 'GB', 'TB']
  let v = n / 1024
  let i = 0
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++ }
  return `${v.toFixed(v < 10 ? 1 : 0)} ${units[i]}`
}

/** The day part of an ISO stamp as the CLI stored it ("2026-03-04T…" gives "2026-03-04"). */
export function dayOf(stamp: string | null | undefined): string {
  return stamp ? stamp.slice(0, 10) : ''
}

export function dateRange(d: Pick<DatasetSummary, 'date_start' | 'date_end'>): string {
  const a = dayOf(d.date_start)
  const b = dayOf(d.date_end)
  if (!a && !b) return '—'
  return a === b ? a : `${a || '…'} to ${b || '…'}`
}

export function formatLabel(d: DatasetSummary): string {
  return d.format ?? (d.kind === 'observations' ? 'auto' : '—')
}

export function datasetHref(name: string): string {
  return `/data/${encodeURIComponent(name)}`
}

// ── Severity ────────────────────────────────────────────────────────────────
export interface SeverityMeta { label: string; tone: Tone; icon: string }

/** Every severity has a word and a glyph; the colour only repeats them. */
export const SEVERITY_META: Readonly<Record<SeverityName, SeverityMeta>> = {
  blocker: { label: 'Blocker', tone: 'err', icon: 'i-lucide-octagon-x' },
  degraded: { label: 'Degraded', tone: 'warn', icon: 'i-lucide-triangle-alert' },
  info: { label: 'Info', tone: 'idle', icon: 'i-lucide-info' }
}

// ── Calendar heatmap ────────────────────────────────────────────────────────
export interface HeatCell {
  day: string
  /** null: the API reported no row for this day. */
  rows: number | null
  /** 0 = no rows; 1 to 4 = sequential steps. */
  level: number
  /** Weekday, Monday = 0, UTC. */
  weekday: number
}
export interface HeatWeek { start: string; cells: (HeatCell | null)[] }

const DAY_MS = 86_400_000
const utc = (day: string): number => Date.parse(`${day}T00:00:00Z`)
const isoDay = (ms: number): string => new Date(ms).toISOString().slice(0, 10)

export function levelFor(rows: number, max: number): number {
  if (rows <= 0 || max <= 0) return 0
  return Math.min(4, Math.max(1, Math.ceil((rows / max) * 4)))
}

/** Weeks (Monday first) from the first to the last day the API returned; days it left out stay empty. */
export function heatWeeks(perDay: readonly DayCount[]): HeatWeek[] {
  const valid = perDay.filter((d) => !Number.isNaN(utc(d.day)))
  if (!valid.length) return []
  const byDay = new Map(valid.map((d) => [d.day, d.rows]))
  const times = valid.map((d) => utc(d.day))
  const first = Math.min(...times)
  const last = Math.max(...times)
  const max = Math.max(...valid.map((d) => d.rows))
  const weekdayOf = (ms: number): number => (new Date(ms).getUTCDay() + 6) % 7
  const weeks: HeatWeek[] = []
  let cursor = first - weekdayOf(first) * DAY_MS
  while (cursor <= last) {
    const cells: (HeatCell | null)[] = []
    for (let i = 0; i < 7; i++) {
      const ms = cursor + i * DAY_MS
      if (ms < first || ms > last) { cells.push(null); continue }
      const day = isoDay(ms)
      const rows = byDay.get(day) ?? null
      cells.push({ day, rows, level: rows === null ? 0 : levelFor(rows, max), weekday: i })
    }
    weeks.push({ start: isoDay(cursor), cells })
    cursor += 7 * DAY_MS
  }
  return weeks
}

export function monthLabel(weekStart: string, previous: string | null): string {
  const m = weekStart.slice(0, 7)
  if (previous !== null && previous.slice(0, 7) === m) return ''
  return new Date(utc(weekStart)).toLocaleDateString(undefined, { month: 'short', timeZone: 'UTC' })
}

export const WEEKDAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'] as const

// ── Recorder ────────────────────────────────────────────────────────────────
/** A recorder whose last poll is older than this is shown as stale (the CLI default poll is far shorter). */
export const STALE_AFTER_S = 300

export type RecorderHealth = 'live' | 'stale' | 'stopped' | 'crashed' | 'unknown' | 'none'

/** Seconds since the last poll, measured now. The status file's own age is only true when it was written. */
export function pollAgeSeconds(r: RecorderSummary, nowMs: number): number | null {
  const t = r.last_poll_utc ? Date.parse(r.last_poll_utc) : Number.NaN
  if (!Number.isNaN(t)) return Math.max(0, (nowMs - t) / 1000)
  return r.last_poll_age_s ?? null
}

export function recorderHealth(r: RecorderSummary, nowMs: number): RecorderHealth {
  if (!r.has_status) return 'none'
  const state = (r.state ?? '').toLowerCase()
  if (state === 'crashed') return 'crashed'
  if (state === 'stopped') return 'stopped'
  const age = pollAgeSeconds(r, nowMs)
  if (age === null) return 'unknown'
  return age > STALE_AFTER_S ? 'stale' : 'live'
}

export interface HealthMeta { label: string; led: string; icon: string }
export const HEALTH_META: Readonly<Record<RecorderHealth, HealthMeta>> = {
  live: { label: 'polling', led: 'status-led ok', icon: 'i-lucide-radio' },
  stale: { label: 'stale', led: 'status-led warn', icon: 'i-lucide-clock-alert' },
  stopped: { label: 'stopped', led: 'status-led idle', icon: 'i-lucide-circle-stop' },
  crashed: { label: 'crashed', led: 'status-led err', icon: 'i-lucide-octagon-x' },
  unknown: { label: 'no poll yet', led: 'status-led idle', icon: 'i-lucide-circle-help' },
  none: { label: 'no status file yet', led: 'status-led idle', icon: 'i-lucide-circle-dashed' }
}

export function fmtAgeSeconds(s: number | null | undefined): string {
  if (s == null) return '—'
  if (s < 90) return `${Math.round(s)} s`
  if (s < 5400) return `${Math.round(s / 60)} min`
  if (s < 172800) return `${Math.round(s / 3600)} h`
  return `${Math.round(s / 86400)} d`
}

/** Which job kind and config run a diagnosis for this dataset, or why none can. */
export function diagnoseConfig(d: DatasetSummary, staticName: string): { config: Record<string, unknown> } | { reason: string } {
  if (d.kind === 'static') return { config: { static: d.name } }
  if (d.kind !== 'observations') return { reason: 'Diagnosis reads recorded observations or a schedule. Arrivals and training frames are checked at build time.' }
  const config: Record<string, unknown> = d.observation_kind === 'trip_update' ? { trip_updates: d.name } : { dataset: d.name }
  if (staticName) config.static = staticName
  return { config }
}
