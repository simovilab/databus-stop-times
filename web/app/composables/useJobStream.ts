import type { Job, JobProgress, JobStreamMessage } from '~/types/api'
import { TERMINAL_JOB_STATES } from '~/types/api'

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

  const log = ref('')
  const logOffset = ref(0) // bytes received so far
  const job = ref<Job | null>(null)
  const progress = ref<JobProgress | null>(null)
  const connected = ref(false)
  const finished = ref(false)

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
      log.value += msg.text
      logOffset.value = end
    } else if (msg.type === 'state') {
      job.value = msg.job
      if (msg.job.progress) progress.value = msg.job.progress
      if (TERMINAL_JOB_STATES.includes(msg.job.state)) {
        finished.value = true
      }
    } else if (msg.type === 'progress') {
      progress.value = msg.progress
    }
  }

  function open() {
    if (stopped) return
    const url = `${wsBase}/api/jobs/${encodeURIComponent(toValue(jobId))}/stream?offset=${logOffset.value}`
    ws = new WebSocket(url)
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
    ws.onclose = () => {
      connected.value = false
      ws = null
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
    log.value = ''
    logOffset.value = 0
    job.value = null
    progress.value = null
    finished.value = false
  }

  onScopeDispose(stop)

  return { log, logOffset, job, progress, connected, finished, start, stop, reset }
}
