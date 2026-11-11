<script setup lang="ts">
useHead({ title: 'models – stoptimes studio' })
const PARTS = [
  { name: 'Registry', does: 'Every registered model and version, with the stage it is in.' },
  { name: 'Model card', does: 'What a model was trained on, its features, and its scores by horizon.' },
  { name: 'Pins', does: 'Which version each deployment serves. Promote a version, or roll a pin back to the previous one.' }
]
</script>

<template>
  <ShellSectionPlaceholder
    title="Models"
    :phase="2"
    summary="The model registry: what exists, how each model scored, and which version is pinned where."
    :parts="PARTS"
  >
    <template #meanwhile>
      Registered models and their runs are in MLflow, at <code>ml.simovi.org</code>.
    </template>
  </ShellSectionPlaceholder>
</template>
