<script setup lang="ts">
useHead({ title: 'data – stoptimes studio' })
const PARTS = [
  { name: 'Sources', does: 'Every registered dataset: archives, GTFS schedules and recordings. Register a new one, or remove one after confirming.' },
  { name: 'Coverage', does: 'For each dataset, which days it covers, how many trips matched and where the gaps are, as a calendar and a table.' },
  { name: 'Diagnosis', does: 'The latest dataset check grouped by severity, with a button to run it again as a job.' },
  { name: 'Build', does: 'Forms that build arrivals and the training frame. Each one starts a job you can follow under Jobs.' },
  { name: 'Recorder', does: 'Per-feed status of the live recorder: last poll, spool size, last flush. Compacting runs as a job.' }
]
</script>

<template>
  <ShellSectionPlaceholder
    title="Data"
    :phase="4"
    summary="The datasets every replay, training run and model depends on, and the jobs that build them."
    :parts="PARTS"
  >
    <template #meanwhile>
      Datasets are registered from the command line with <code>stoptimes data add</code>. Replay jobs under Jobs
      already take registered dataset names.
    </template>
  </ShellSectionPlaceholder>
</template>
