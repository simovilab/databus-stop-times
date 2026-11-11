<script setup lang="ts">
useHead({ title: 'new experiment – stoptimes studio' })
const { data: options, error, refresh } = useTrainOptions()
</script>

<template>
  <div v-if="options?.available" class="contents">
    <TrainBuilder :doc="null" :options="options" />
  </div>
  <div v-else class="p-3">
    <UAlert v-if="error && !options" color="error" variant="subtle" title="Could not read the builder options." :description="error.message">
      <template #actions><UButton label="Try again" size="xs" variant="outline" @click="() => refresh()" /></template>
    </UAlert>
    <UAlert v-else-if="options" color="neutral" variant="subtle" title="Training is not available on this server." :description="options.reason ?? 'The train package is not installed.'" />
    <div v-else class="skel w-64" aria-busy="true" />
  </div>
</template>
