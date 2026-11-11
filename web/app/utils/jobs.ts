// Presentation helpers for Studio jobs. Pure functions; no Vue.
import type { Job, JobKind, JobState } from '~/types/api'
import { TERMINAL_JOB_STATES } from '~/types/api'

export type Tone = 'ok' | 'warn' | 'err' | 'idle' | 'live'

export interface StateMeta {
  label: string
  tone: Tone
  /** Every state has its own glyph, so it never depends on colour alone. */
  icon: string
}

export const JOB_STATE_META: Readonly<Record<JobState, StateMeta>> = {
  queued: { label: 'queued', tone: 'idle', icon: 'i-lucide-clock' },
  running: { label: 'running', tone: 'live', icon: 'i-lucide-loader' },
  succeeded: { label: 'succeeded', tone: 'ok', icon: 'i-lucide-check' },
  failed: { label: 'failed', tone: 'err', icon: 'i-lucide-x' },
  cancelled: { label: 'cancelled', tone: 'idle', icon: 'i-lucide-ban' },
  lost: { label: 'lost', tone: 'warn', icon: 'i-lucide-unlink' }
}

export const JOB_STATES = Object.keys(JOB_STATE_META) as JobState[]

/** Human names for job kinds, in the user's words rather than the CLI's. */
export const JOB_KIND_LABEL: Readonly<Record<JobKind, string>> = {
  'train.run': 'Train model',
  'data.arrivals': 'Build arrivals',
  'data.frame': 'Build training frame',
  'data.diagnose': 'Diagnose dataset',
  'record.compact': 'Compact recordings',
  'val.replay': 'Replay validation',
  'val.walk_forward': 'Walk-forward validation',
  'val.figures': 'Validation figures',
  'models.publish': 'Publish model'
}

export function isTerminal(state: JobState): boolean {
  return TERMINAL_JOB_STATES.includes(state)
}

export function isActive(job: Pick<Job, 'state'>): boolean {
  return !isTerminal(job.state)
}

function ms(iso: string | null | undefined): number | null {
  if (!iso) return null
  const t = Date.parse(iso)
  return Number.isNaN(t) ? null : t
}

/** Wall time the job has run (or ran). null before it starts. */
export function jobDurationMs(job: Job, now: number): number | null {
  const start = ms(job.started_at)
  if (start === null) return null
  return Math.max(0, (ms(job.finished_at) ?? now) - start)
}

/** Time spent waiting in the queue. */
export function jobWaitMs(job: Job, now: number): number | null {
  const created = ms(job.created_at)
  if (created === null) return null
  return Math.max(0, (ms(job.started_at) ?? (job.state === 'queued' ? now : created)) - created)
}

export function fmtDuration(msValue: number | null): string {
  if (msValue === null) return '—'
  const s = msValue / 1000
  if (s < 10) return `${s.toFixed(1)} s`
  if (s < 60) return `${Math.round(s)} s`
  const m = Math.floor(s / 60)
  if (m < 60) return `${m} m ${String(Math.floor(s % 60)).padStart(2, '0')} s`
  const h = Math.floor(m / 60)
  return `${h} h ${String(m % 60).padStart(2, '0')} m`
}

const rtf = new Intl.RelativeTimeFormat(undefined, { numeric: 'auto', style: 'short' })

/** "3 min. ago" for recent times, a date for older ones. */
export function fmtAgo(iso: string | null | undefined, now: number): string {
  const t = ms(iso)
  if (t === null) return '—'
  const diff = (t - now) / 1000
  const abs = Math.abs(diff)
  if (abs < 45) return 'just now'
  if (abs < 3600) return rtf.format(Math.round(diff / 60), 'minute')
  if (abs < 86400) return rtf.format(Math.round(diff / 3600), 'hour')
  if (abs < 86400 * 7) return rtf.format(Math.round(diff / 86400), 'day')
  return new Date(t).toLocaleDateString()
}

export function fmtStamp(iso: string | null | undefined): string {
  const t = ms(iso)
  return t === null ? '—' : new Date(t).toLocaleString()
}

const SAFE_ARG = /^[A-Za-z0-9_@%+=:,./-]+$/

/** One argument quoted for a POSIX shell, so the line pastes and runs as is. */
export function shellQuote(arg: string): string {
  if (arg !== '' && SAFE_ARG.test(arg)) return arg
  return `'${arg.replace(/'/g, `'"'"'`)}'`
}

/**
 * The command as display lines: the program and subcommand first, then one
 * `--option value…` group per line. Joined with a backslash-newline it is one valid shell line.
 */
export function commandLines(argv: readonly string[]): string[] {
  const groups: string[][] = []
  for (const arg of argv) {
    if (groups.length === 0 || arg.startsWith('--')) groups.push([])
    groups[groups.length - 1]!.push(shellQuote(arg))
  }
  return groups.map((g) => g.join(' '))
}

/** The exact command, pasteable into a POSIX shell. */
export function commandText(argv: readonly string[]): string {
  return commandLines(argv).join(' \\\n  ')
}

export function shortJobId(id: string): string {
  return id.length > 12 ? id.slice(0, 12) : id
}
