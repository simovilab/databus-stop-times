// Training-curve helpers: merging stream messages, thinning for drawing, summaries.
import type { JobCurveMessage, TrainingCurve } from '~/types/api'

export interface CurveRow {
  round: number
  train: number | null
  val: number | null
}

/** The curve after applying one stream message. Rounds already held are skipped, so a replay is a no-op. */
export function mergeCurve(curve: TrainingCurve | null, msg: JobCurveMessage): TrainingCurve {
  const base: TrainingCurve = curve ?? {
    metric: msg.metric, unit: msg.unit, n_estimators: msg.n_estimators, rounds: [], train: [],
    val: null, best_round: null, stopped_early: false, n_rounds: 0, complete: false
  }
  const last = base.rounds.length ? base.rounds[base.rounds.length - 1]! : 0
  const fresh = msg.points.filter((p) => p[0] > last)
  const hasVal = base.val !== null || fresh.some((p) => p[2] !== null)
  const rounds = base.rounds.concat(fresh.map((p) => p[0]))
  return {
    metric: msg.metric || base.metric,
    unit: msg.unit || base.unit,
    n_estimators: msg.n_estimators ?? base.n_estimators,
    rounds,
    train: base.train.concat(fresh.map((p) => p[1])),
    val: hasVal ? (base.val ?? base.rounds.map(() => null)).concat(fresh.map((p) => p[2])) : null,
    best_round: msg.final ? msg.best_round : base.best_round,
    stopped_early: msg.final ? msg.stopped_early : base.stopped_early,
    n_rounds: rounds.length,
    complete: msg.final || base.complete
  }
}

export function curveRows(c: TrainingCurve): CurveRow[] {
  return c.rounds.map((round, i) => ({ round, train: c.train[i] ?? null, val: c.val ? (c.val[i] ?? null) : null }))
}

/**
 * At most about `max` rows for drawing: an even stride, always keeping the first row, the last
 * row and the best round, so the end labels and the best marker sit on real data.
 */
export function thinRows(rows: CurveRow[], best: number | null, max = 400): CurveRow[] {
  if (rows.length <= max) return rows
  const step = Math.ceil(rows.length / max)
  return rows.filter((r, i) => i % step === 0 || i === rows.length - 1 || r.round === best)
}

export interface CurveSummary {
  round: number
  train: number | null
  val: number | null
  best: number | null
  bestRound: number | null
}

export function summarizeCurve(c: TrainingCurve): CurveSummary | null {
  const n = c.rounds.length
  if (!n) return null
  const bestRound = c.val ? (c.best_round ?? bestOf(c.val)) : null
  const idx = bestRound === null ? -1 : c.rounds.indexOf(bestRound)
  return {
    round: c.rounds[n - 1]!,
    train: c.train[n - 1] ?? null,
    val: c.val ? (c.val[n - 1] ?? null) : null,
    best: idx >= 0 && c.val ? (c.val[idx] ?? null) : null,
    bestRound
  }
}

function bestOf(vals: Array<number | null>): number | null {
  let at = -1
  vals.forEach((v, i) => {
    if (v !== null && (at < 0 || v < (vals[at] as number))) at = i
  })
  return at < 0 ? null : at + 1
}

/** A handful of evenly spaced rows plus the best and the last, for the table view. */
export function tableRows(rows: CurveRow[], best: number | null, count = 12): CurveRow[] {
  if (rows.length <= count) return rows
  const step = (rows.length - 1) / (count - 1)
  const picked = new Map<number, CurveRow>()
  for (let i = 0; i < count; i++) {
    const r = rows[Math.round(i * step)]!
    picked.set(r.round, r)
  }
  const b = rows.find((r) => r.round === best)
  if (b) picked.set(b.round, b)
  return [...picked.values()].sort((a, c) => a.round - c.round)
}

/** A loss with a sensible precision: one decimal, grouped thousands. */
export function fmtLoss(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—'
  return v.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })
}

/** Axis tick decimals so neighbouring ticks never read the same: 0 for wide spans, more for narrow ones. */
export function tickDecimals(lo: number, hi: number): number {
  const span = Math.abs(hi - lo)
  if (!Number.isFinite(span) || span >= 10) return 0
  return span >= 1 ? 1 : 2
}

/** Round, evenly spaced x ticks (1, 2, 5 times a power of ten) from 0 to `end`, about `count` of them. */
export function niceTicks(end: number, count = 6): number[] {
  if (!(end > 0)) return [0]
  const raw = end / Math.max(1, count - 1)
  const mag = 10 ** Math.floor(Math.log10(raw))
  const step = ([1, 2, 5, 10].find((m) => m * mag >= raw) ?? 10) * mag
  const out: number[] = []
  for (let v = 0; v <= end + 1e-9; v += step) out.push(Math.round(v))
  return out
}

/** "58 s", "2 min 10 s", "1 h 05 min": a duration in whole seconds, short. */
export function fmtEta(seconds: number): string {
  const s = Math.max(0, Math.round(seconds))
  if (s < 60) return `${s} s`
  const m = Math.floor(s / 60)
  if (m < 60) return `${m} min ${String(s % 60).padStart(2, '0')} s`
  return `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, '0')} min`
}

export interface RateSample {
  t: number
  round: number
}

/**
 * Rounds per second over the samples (oldest first, `t` in ms), or null while the window is too
 * short or nothing moved. Needs at least 1.5 s of history so the first round's burst is not a rate.
 */
export function roundsPerSecond(samples: readonly RateSample[]): number | null {
  if (samples.length < 2) return null
  const a = samples[0]!
  const b = samples[samples.length - 1]!
  const dt = (b.t - a.t) / 1000
  if (dt < 1.5 || b.round <= a.round) return null
  return (b.round - a.round) / dt
}
