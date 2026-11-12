<script setup lang="ts">
// The keyboard reference, opened with `?`.
const open = defineModel<boolean>('open', { default: false })
const { enabled, set } = useShortcutsEnabled()

const KEYS: ReadonlyArray<{ keys: string[]; does: string }> = [
  ...SECTIONS.map((s) => ({ keys: ['g', s.key], does: `Go to ${s.label}` })),
  { keys: ['?'], does: 'Show this list' },
  { keys: ['esc'], does: 'Close a dialog' }
]
</script>

<template>
  <UModal v-model:open="open" title="Keyboard" description="Press the keys one after the other." :ui="{ content: 'max-w-sm' }">
    <template #body>
      <dl class="keys">
        <template v-for="k in KEYS" :key="k.does">
          <dt>
            <kbd v-for="(key, i) in k.keys" :key="i" class="kbd">{{ key }}</kbd>
          </dt>
          <dd>{{ k.does }}</dd>
        </template>
      </dl>
      <USwitch
        class="mt-4"
        :model-value="enabled"
        label="Single-key shortcuts"
        description="Turn off if letter keys trigger things by accident. The buttons keep working."
        @update:model-value="set(Boolean($event))"
      />
    </template>
  </UModal>
</template>

<style scoped>
.keys { display: grid; grid-template-columns: auto 1fr; gap: 6px 16px; align-items: center; font-size: 12px; }
.keys dt { display: inline-flex; gap: 4px; }
.keys dd { color: var(--color-main); }
</style>
