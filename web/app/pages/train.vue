<script setup lang="ts">
useHead({ title: 'train – stoptimes studio' })
const PARTS = [
  { name: 'Experiments', does: 'Saved experiments, a form to build or edit one, and the plan a run would execute before you start it.' },
  { name: 'Runs', does: 'Training jobs with a live log and progress. Results show error by horizon against the baselines, with a link to the run in MLflow.' }
]
</script>

<template>
  <ShellSectionPlaceholder
    title="Train"
    :phase="3"
    summary="Define an experiment, check what it will do, run it as a job and compare the result with the baselines."
    :parts="PARTS"
  >
    <template #meanwhile>
      The experiment builder runs in a terminal with <code>stoptimes train ui</code>. This section will use the same
      experiments, through the API.
    </template>
  </ShellSectionPlaceholder>
</template>
