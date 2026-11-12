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
