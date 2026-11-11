<script setup lang="ts">
// Builder side panel: the YAML as last saved, and the plan.
import type { ExperimentPlan } from '~/types/api'

defineProps<{
  yaml: string | null
  plan: ExperimentPlan | null
  planError: string | null
  planBusy: boolean
  canPlan: boolean
}>()
defineEmits<{ plan: [] }>()
</script>

<template>
  <aside class="sp">
    <section class="panel" aria-labelledby="sp-plan">
      <div class="panel-header">
        <h2 id="sp-plan" class="micro-label">Plan</h2>
        <UButton label="Check plan" icon="i-lucide-list-checks" size="xs" color="neutral" variant="outline"
          :loading="planBusy" :disabled="!canPlan" @click="$emit('plan')" />
      </div>
      <div class="sp__body">
        <p v-if="!canPlan" class="sp__dim">Save the experiment to check what a run would do.</p>
        <p v-else-if="planError" class="sp__bad" role="alert">{{ planError }}</p>
        <p v-else-if="!plan" class="sp__dim">Shows the artifact a run would write and whether its datasets are found.</p>
        <template v-else>
          <dl>
            <div class="kv-row"><dt class="k">artifact</dt><dd class="v">{{ plan.artifact_id }}</dd></div>
            <div class="kv-row"><dt class="k">registry</dt><dd class="v">{{ plan.registry.kind }}</dd></div>
            <div class="kv-row"><dt class="k">can run</dt><dd class="v" :class="plan.can_run ? 'text-ok' : 'text-err'">{{ plan.can_run ? 'yes' : 'no' }}</dd></div>
          </dl>
          <p v-if="!plan.can_run && plan.reason" class="sp__bad">{{ plan.reason }}</p>
          <p v-if="plan.artifact_exists" class="sp__warn">This artifact already exists. A run needs overwrite.</p>
          <ul v-if="plan.datasets.length" class="sp__ds" aria-label="Datasets">
            <li v-for="d in plan.datasets" :key="d.name">
              <UIcon :name="d.found ? 'i-lucide-check' : 'i-lucide-x'" class="size-3" :class="d.found ? 'text-ok' : 'text-err'" aria-hidden="true" />
              <span class="text-bright">{{ d.name }}</span>
              <span class="sp__dim">{{ d.found ? (d.where ?? 'found') : 'not found' }}</span>
            </li>
          </ul>
          <details class="sp__raw">
            <summary>Plan as the CLI prints it</summary>
            <pre>{{ JSON.stringify(plan.plan, null, 2) }}</pre>
          </details>
        </template>
      </div>
    </section>

    <section class="panel" aria-labelledby="sp-yaml">
      <div class="panel-header"><h2 id="sp-yaml" class="micro-label">YAML as saved</h2></div>
      <pre v-if="yaml" class="sp__yaml" tabindex="0">{{ yaml }}</pre>
      <p v-else class="sp__body sp__dim">Nothing saved yet.</p>
    </section>
  </aside>
</template>

<style scoped>
.sp { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
.sp__body { padding: 10px; display: flex; flex-direction: column; gap: 8px; }
.sp__dim { font-size: 11px; line-height: 1.6; color: var(--color-dim); }
.sp__bad { font-size: 11px; line-height: 1.6; color: var(--color-err); border-left: 2px solid var(--color-err); padding: 2px 10px; }
.sp__warn { font-size: 11px; line-height: 1.6; color: var(--color-main); border-left: 2px solid var(--color-warn); padding: 2px 10px; }
.sp__ds { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 4px; font-size: 11px; }
.sp__ds li { display: flex; align-items: center; gap: 8px; }
.sp__raw { font-size: 11px; color: var(--color-dim); }
.sp__raw summary { cursor: pointer; width: fit-content; }
.sp__raw summary:hover { color: var(--color-main); }
.sp__raw pre, .sp__yaml { margin: 0; padding: 8px 10px; max-height: 360px; overflow: auto; font-size: 10.5px; line-height: 1.55; background: var(--color-void); color: var(--color-main); }
.sp__raw pre { margin-top: 6px; border: 1px solid var(--color-hair); }
</style>
