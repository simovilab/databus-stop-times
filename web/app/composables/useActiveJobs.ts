import type { Job } from '~/types/api'

/**
 * Queued and running jobs, shared by the header indicator and the Overview.
 * One poller (started by the layout via `poll`) keeps it fresh.
 */
export function useActiveJobs() {
  const jobs = useState<Job[]>('active-jobs', () => [])
  const reachable = useState<boolean | null>('active-jobs-ok', () => null)
  const api = useApi()

  async function refresh() {
    try {
      const [running, queued] = await Promise.all([
        api.listJobs({ state: 'running', limit: 50 }),
        api.listJobs({ state: 'queued', limit: 50 })
      ])
      jobs.value = [...running, ...queued]
      reachable.value = true
    } catch {
      reachable.value = false
    }
  }

  return { jobs, reachable, refresh }
}
