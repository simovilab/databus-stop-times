<script setup lang="ts">
// Stands where an operator action would be, for viewers: says why, offers nothing.
withDefaults(defineProps<{ what?: string }>(), { what: undefined })
</script>

<template>
  <span class="ro" :title="what ? `${what} needs an operator token.` : 'This needs an operator token.'">
    <UIcon name="i-lucide-eye" class="size-3" aria-hidden="true" />
    <span>Read-only access<template v-if="what"><span class="sr-only">: {{ what.toLowerCase() }} needs an operator token</span></template></span>
  </span>
</template>

<style scoped>
.ro {
  display: inline-flex; align-items: center; gap: 6px;
  height: 24px; padding: 0 8px;
  font-size: 11px; color: var(--color-dim);
  border: 1px dashed var(--color-line);
  white-space: nowrap;
}
</style>
