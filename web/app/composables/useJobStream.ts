import type { Job, JobProgress, JobStreamMessage, TrainingCurve } from '~/types/api'
import { mergeCurve } from '~/utils/curve'
import { TERMINAL_JOB_STATES } from '~/types/api'
import { LogLines } from '~/utils/logLines'

const MAX_BACKOFF_MS = 10_000

/**
 * Log + state + progress stream for one job: WS /api/jobs/{id}/stream?offset=<bytes>.
 * Reconnects with backoff, resuming from the end of the last received log chunk, so
 * no log text is lost or duplicated. Stops for good once the job is terminal.
 * Cleans up on unmount. Browser only (the app is ssr:false).
 */
export function useJobStream(jobId: MaybeRefOrGetter<string>) {
  const baseURL = useRuntimeConfig().public.apiBase as string
  const wsBase = baseURL.replace(/^http/, 'ws')

  // The log lives in a plain line buffer (see utils/logLines); `lineCount` is the
  // reactive signal. A string ref would be re-copied on every chunk.
  const lines = new LogLines()
  const lineCount = ref(0)
  const logVersion = ref(0) // bumps on every append, even within an open line
  const logOffset = ref(0) // bytes received so far
  const job = ref<Job | null>(null)
  const progress = ref<JobProgress | null>(null)
  // Training curve so far. The server replays it from round 1 on every (re)connect;
  // merging by round makes the replay harmless.
  const curve = shallowRef<TrainingCurve | null>(null)
  const connected = ref(false)
  const finished = ref(false)
  const missing = ref(false)

  let ws: WebSocket | null = null
  let retry: ReturnType<typeof setTimeout> | undefined
  let attempt = 0
  let stopped = true
  const encoder = new TextEncoder()

  function handle(msg: JobStreamMessage) {
    if (msg.type === 'log') {
      // offset is the byte position of this chunk; ignore replays we already have.
      const end = msg.offset + encoder.encode(msg.text).length
      if (end <= logOffset.value) return
      // Replays can overlap what we have: keep only the unseen tail of the chunk.
      const seen = logOffset.value - msg.offset
      const text = seen > 0 ? new TextDecoder().decode(encoder.encode(msg.text).slice(seen)) : msg.text
      lineCount.value = lines.append(text)
      logVersion.value++
      logOffset.value = end
    } else if (msg.type === 'state') {
      job.value = msg.job
      if (msg.job.progress) progress.value = msg.job.progress
      if (TERMINAL_JOB_STATES.includes(msg.job.state)) {
        finished.value = true
      }
    } else if (msg.type === 'progress') {
      progress.value = msg.progress
    } else if (msg.type === 'curve') {
      curve.value = mergeCurve(curve.value, msg)
    }
  }

  function open() {
    if (stopped) return
    const url = `${wsBase}/api/jobs/${encodeURIComponent(toValue(jobId))}/stream?offset=${logOffset.value}`
    ws = new WebSocket(url, wsProtocols())
    ws.onopen = () => {
      connected.value = true
      attempt = 0
    }
    ws.onmessage = (ev: MessageEvent) => {
      try {
        handle(JSON.parse(ev.data as string) as JobStreamMessage)
      } catch {
        /* ignore malformed frame */
      }
    }
    ws.onclose = (ev: CloseEvent) => {
      connected.value = false
      ws = null
      // 4401: the token was not accepted; the sign-in screen takes over.
      if (lockOnWsClose(ev.code)) {
        stopped = true
        return
      }
      // 1008: the server refused (no such job); retrying cannot help.
      if (ev.code === 1008) {
        missing.value = true
        return
      }
      if (stopped || finished.value) return
      const delay = Math.min(MAX_BACKOFF_MS, 500 * 2 ** attempt++)
      retry = setTimeout(open, delay)
    }
    ws.onerror = () => ws?.close()
  }

  function start() {
    if (!import.meta.client || !stopped) return
    stopped = false
    open()
  }

  function stop() {
    stopped = true
    clearTimeout(retry)
    ws?.close()
    ws = null
    connected.value = false
  }

  /** Forget everything and replay from byte 0 (e.g. when the job id changes). */
  function reset() {
    stop()
    lines.clear()
    lineCount.value = 0
    logVersion.value++
    logOffset.value = 0
    job.value = null
    progress.value = null
    curve.value = null
    finished.value = false
    missing.value = false
  }

  onScopeDispose(stop)

  return { lines, lineCount, logVersion, logOffset, job, progress, curve, connected, finished, missing, start, stop, reset }
}
