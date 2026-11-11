<script setup lang="ts">
import type { ExperimentDoc } from '~/types/api'

const route = useRoute()
const api = useApi()
const name = computed(() => String(route.params.name))
useHead({ title: () => `${name.value} – stoptimes studio` })

const { data: options } = useTrainOptions()
const { data: doc, error, refresh } = useAsyncData<ExperimentDoc | null>(() => `experiment:${name.value}`, () => api.getExperiment(name.value), { default: () => null })
</script>

<template>
  <div v-if="doc && options" class="contents">
    <TrainBuilder :key="doc.name" :doc="doc" :options="options" />
  </div>
  <div v-else class="p-3">
    <NuxtLink to="/train" class="text-dim text-[11px] hover:text-main">Experiments</NuxtLink>
    <UAlert v-if="error" color="error" variant="subtle" class="mt-3"
      :title="error.statusCode === 404 ? `No experiment named ${name}.` : `Could not read ${name}.`" :description="error.message">
      <template #actions><UButton label="Try again" size="xs" variant="outline" @click="() => refresh()" /></template>
    </UAlert>
    <div v-else class="skel w-64 mt-3" aria-busy="true" />
  </div>
</template>
