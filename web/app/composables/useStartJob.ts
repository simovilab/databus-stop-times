import type { Job, JobKind } from '~/types/api'
import { ApiError } from '~/composables/useApi'
import { toFormErrors, type FormErrors } from '~/utils/fieldErrors'

/** Start a job from a form: busy flag, server field errors (422) and the started job. */
export function useStartJob(kind: JobKind, fields: readonly string[]) {
  const api = useApi()
  const busy = ref(false)
  const started = ref<Job | null>(null)
  const errors = ref<FormErrors>({ fields: {}, general: [] })

  /** Messages for one field, joined; undefined when it has none. */
  function err(field: string): string | undefined {
    const m = errors.value.fields[field]
    return m?.length ? m.join('; ') : undefined
  }

  async function submit(config: Record<string, unknown>): Promise<Job | null> {
    if (busy.value) return null
    busy.value = true
    started.value = null
    errors.value = { fields: {}, general: [] }
    try {
      const job = await api.createJob({ kind, label: null, config })
      started.value = job
      return job
    } catch (e) {
      if (e instanceof ApiError && e.status === 422) errors.value = toFormErrors(e.detail, fields)
      else errors.value = { fields: {}, general: [e instanceof ApiError ? e.message : 'Could not start the job.'] }
      return null
    } finally {
      busy.value = false
    }
  }

  return { busy, started, errors, err, submit }
}
