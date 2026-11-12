// Pure helpers for the experiment builder. No Vue.
import type {
  ExperimentJson,
  FamilyOption,
  NamedOption,
  ParamValue,
  SplitKind,
  TrainDataset,
  TrainOptions
} from '~/types/api'
import { EXPERIMENT_NAME_PATTERN, RESERVED_EXPERIMENT_NAMES } from '~/types/api'

export function cloneDeep<T>(v: T): T {
  return JSON.parse(JSON.stringify(v)) as T
}

/** A param the form edits directly: a plain number, string, boolean or null. */
export function isScalar(v: unknown): v is string | number | boolean | null {
  return v === null || ['string', 'number', 'boolean'].includes(typeof v)
}

/** A tuning spec ({kind: "range"} / {kind: "choices"}) or any other non-scalar: shown, never edited. */
export function paramSummary(v: unknown): string {
  if (v && typeof v === 'object' && !Array.isArray(v)) {
    const o = v as Record<string, unknown>
    if (o.kind === 'range') {
      const step = o.step != null ? `, step ${o.step}` : ''
      return `range ${o.low} to ${o.high}${step}${o.log ? ', log scale' : ''}`
    }
    if (o.kind === 'choices' && Array.isArray(o.choices)) return `one of ${o.choices.map(String).join(', ')}`
  }
  return JSON.stringify(v)
}

/** Text typed into a param field, turned back into the type the param already has. */
export function coerceParam(text: string, previous: unknown, typeHint: string): string | number | null {
  const t = text.trim()
  const numeric = typeof previous === 'number' || /\b(int|float|number)\b/i.test(typeHint)
  if (t === '') return numeric || previous === null ? null : ''
  if (numeric && /^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(t)) return Number(t)
  return text
}

export function familyDefaults(family: FamilyOption | undefined): Record<string, ParamValue> {
  const out: Record<string, ParamValue> = {}
  for (const p of family?.params ?? []) if (p.default !== undefined) out[p.name] = p.default as ParamValue
  return out
}

export function blankExperiment(options: TrainOptions | null): ExperimentJson {
  const family = options?.families[0]
  return {
    name: '',
    data: { sources: [], datasets: [], start_date: null, end_date: null, routes: [] },
    target: options?.targets[0]?.name ?? '',
    model: { family: family?.name ?? '', params: familyDefaults(family) },
    features: [],
    split: { kind: 'time', train_fraction: 0.8, test_fraction: 0.2 },
    seed: 42,
    outputs: { tags: [] },
    baselines: [...(options?.default_baselines ?? [])]
  }
}

/** The body for PUT: empty optional values become what the contract expects (no routes means all). */
export function toPayload(draft: ExperimentJson): ExperimentJson {
  const out = cloneDeep(draft)
  out.data = { ...out.data, start_date: out.data.start_date || null, end_date: out.data.end_date || null }
  out.data.routes = out.data.routes?.length ? out.data.routes : null as unknown as string[]
  out.target = out.target.trim()
  return out
}

export function nameProblem(name: string, taken: readonly string[]): string | null {
  if (!name) return 'Give the experiment a name.'
  if (RESERVED_EXPERIMENT_NAMES.includes(name)) return `"${name}" is used by a page of this section. Choose another name.`
  if (!EXPERIMENT_NAME_PATTERN.test(name)) return 'Use letters, digits and . _ = - only, starting with a letter or digit (128 characters at most).'
  if (taken.includes(name)) return 'An experiment with this name is already saved.'
  return null
}

export function setSplitKind(split: ExperimentJson['split'], kind: SplitKind): ExperimentJson['split'] {
  const { train_fraction, test_fraction, n_folds, ...rest } = split
  if (kind === 'kfold') return { ...rest, kind, n_folds: n_folds ?? 5 }
  return { ...rest, kind, train_fraction: train_fraction ?? 0.8, test_fraction: test_fraction ?? 0.2 }
}

export function splitLabel(kind: string | null): string {
  return kind === 'kfold' ? 'k-fold' : (kind ?? '—')
}

export interface FeatureGroup {
  tag: string
  features: NamedOption[]
}

/** Features grouped by their first tag; names the registry does not know go last. */
export function groupFeatures(all: readonly NamedOption[], selected: readonly string[]): FeatureGroup[] {
  const groups = new Map<string, NamedOption[]>()
  for (const f of all) {
    const tag = f.tags[0] ?? 'other'
    groups.set(tag, [...(groups.get(tag) ?? []), f])
  }
  const known = new Set(all.map((f) => f.name))
  const unknown = selected.filter((n) => !known.has(n)).map((name) => ({ name, description: 'Not in the feature registry.', tags: [] }))
  const out = [...groups.entries()].map(([tag, features]) => ({ tag, features }))
  return unknown.length ? [...out, { tag: 'not in registry', features: unknown }] : out
}

/** Wraps FastAPI detail so a nested problem keeps its path: split.n_folds becomes "n_folds: msg" under "split". */
export function withSubPaths(detail: unknown): unknown {
  if (!Array.isArray(detail)) return detail
  return detail.map((item) => {
    const e = item as { loc?: unknown; msg?: unknown }
    if (!Array.isArray(e?.loc) || e.loc.length < 2 || typeof e.msg !== 'string') return item
    const loc = e.loc.filter((p) => p !== 'body' && p !== 'experiment')
    return { ...e, loc: loc.slice(0, 1), msg: loc.length > 1 ? `${loc.slice(1).join('.')}: ${e.msg}` : e.msg }
  })
}

export const EXPERIMENT_FIELDS = ['name', 'data', 'target', 'model', 'features', 'split', 'seed', 'outputs', 'baselines'] as const
export type ExperimentField = (typeof EXPERIMENT_FIELDS)[number]

export function listFromText(text: string): string[] {
  return text.split(/[\s,]+/).map((s) => s.trim()).filter(Boolean)
}

export interface FeatureAvailability {
  /** The live frame that limits the choice. */
  dataset: string
  names: ReadonlySet<string>
}

/** The first selected dataset that restricts features (a live frame), as the server's own rule picks it. */
export function featureAvailability(selected: readonly string[], datasets: readonly TrainDataset[] | null): FeatureAvailability | null {
  for (const name of selected) {
    const d = datasets?.find((x) => x.name === name)
    if (d?.live && d.features) return { dataset: d.name, names: new Set(d.features) }
  }
  return null
}

/** Chosen features the dataset does not have. */
export function unavailableFeatures(chosen: readonly string[], avail: FeatureAvailability | null): string[] {
  return avail ? chosen.filter((n) => !avail.names.has(n)) : []
}

const LIVE_REFUSAL = /^not available in live frame (\S+): (.+?); a live frame has: (.+)$/s

function joinNames(names: readonly string[]): string {
  return names.length < 3 ? names.join(' and ') : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`
}

/**
 * A server problem in plain words. The live-frame refusal ("not available in live frame X: a, b;
 * a live frame has: ...") becomes a sentence that says what to do; the long list of valid names is
 * already in the feature picker, so only its length is kept. Anything else passes through, capitalised.
 */
export function plainProblem(msg: string): string {
  const m = LIVE_REFUSAL.exec(msg.trim())
  if (m) {
    const bad = m[2]!.split(',').map((x) => x.trim()).filter(Boolean)
    const have = m[3]!.split(',').length
    return `${joinNames(bad)} ${bad.length === 1 ? 'is' : 'are'} not in the live frame ${m[1]}. A live frame holds ${have} features, listed under Features; remove ${bad.length === 1 ? 'this one' : 'these'} there or pick another dataset.`
  }
  const t = msg.trim()
  return t ? t.charAt(0).toUpperCase() + t.slice(1) : t
}

/** A 422 detail (a string or {msg}[]) as one line; null when it holds nothing to show. */
export function detailText(detail: unknown): string | null {
  if (typeof detail === 'string') return plainProblem(detail)
  if (!Array.isArray(detail)) return null
  const msgs = detail.map((d) => (d as { msg?: unknown })?.msg).filter((m): m is string => typeof m === 'string')
  return msgs.length ? msgs.map(plainProblem).join(' ') : null
}

/** One line for a dataset in a picker: kind, live, rows and days when known. */
export function datasetNote(d: TrainDataset): string {
  const parts = [d.live ? 'live frame' : d.kind]
  if (d.row_count != null) parts.push(`${d.row_count.toLocaleString('en-US')} rows`)
  if (d.date_start && d.date_end) parts.push(`${d.date_start.slice(0, 10)} to ${d.date_end.slice(0, 10)}`)
  return parts.join(', ')
}
