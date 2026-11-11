<script setup lang="ts">
// API reachability, checked every 15 s while the tab is visible.
const api = useApi()
const ok = useState<boolean | null>('api-health', () => null)

useVisibleInterval(async () => {
  try {
    await api.getHealth()
    ok.value = true
  } catch {
    ok.value = false
  }
}, 15000)

const led = computed(() => (ok.value === null ? 'status-led idle' : ok.value ? 'status-led ok' : 'status-led err'))
const label = computed(() => (ok.value === null ? 'checking' : ok.value ? 'online' : 'offline'))
</script>

<template>
  <span class="inline-flex items-center gap-2" role="status" :aria-label="`API ${label}`">
    <span class="micro-label">api</span>
    <span :class="led" aria-hidden="true" />
    <span>{{ label }}</span>
  </span>
</template>
