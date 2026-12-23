import type { PerPredictorMetric } from '~/types/api'

/** Standings sort key: like-for-like MAE, or overall MAE when no prediction moment is shared. */
export function rankingMae(m: PerPredictorMetric): number {
  return m.common_mae ?? m.mae
}

export function fmtCoverage(share: number | null | undefined): string {
  return share === null || share === undefined || !Number.isFinite(share) ? '—' : `${Math.round(share * 100)}%`
}

/** What the like-for-like numbers mean, for the foot of a standings panel. */
export function likeForLikeNote(metrics: readonly PerPredictorMetric[]): string {
  const shared = metrics[0]?.common_count ?? 0
  if (!shared) return 'No prediction was answered by every predictor, so they are ranked by overall MAE.'
  return `Like-for-like compares only the ${shared.toLocaleString()} predictions every predictor made, so skipping hard ones doesn't help. Coverage is the share of all predictions a predictor made.`
}
