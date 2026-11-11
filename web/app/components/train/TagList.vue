<script setup lang="ts">
// A list of short strings: chips with a remove button and one field to add more.
// Enter, comma or leaving the field adds what is typed.
const props = defineProps<{ label: string; placeholder?: string; disabled?: boolean }>()
const items = defineModel<string[]>({ required: true })
const text = ref('')

function commit() {
  const added = listFromText(text.value).filter((t) => !items.value.includes(t))
  if (added.length) items.value = [...items.value, ...added]
  text.value = ''
}
function remove(item: string) {
  items.value = items.value.filter((i) => i !== item)
}
</script>

<template>
  <div class="tl">
    <ul v-if="items.length" class="tl__items" :aria-label="props.label">
      <li v-for="i in items" :key="i" class="tl__item">
        <span>{{ i }}</span>
        <button v-if="!disabled" type="button" class="tl__x" :aria-label="`Remove ${i}`" @click="remove(i)">
          <UIcon name="i-lucide-x" class="size-3" aria-hidden="true" />
        </button>
      </li>
    </ul>
    <UInput
      v-if="!disabled"
      v-model="text"
      size="xs"
      autocomplete="off"
      spellcheck="false"
      class="w-full"
      :placeholder="placeholder ?? 'Type a value, press Enter'"
      :aria-label="`Add to ${props.label}`"
      @keydown.enter.prevent="commit"
      @keydown.,.prevent="commit"
      @blur="commit"
    />
    <p v-else-if="!items.length" class="tl__none">none</p>
  </div>
</template>

<style scoped>
.tl { display: flex; flex-direction: column; gap: 6px; }
.tl__items { display: flex; flex-wrap: wrap; gap: 4px; list-style: none; margin: 0; padding: 0; }
.tl__item { display: inline-flex; align-items: center; gap: 4px; padding: 2px 4px 2px 8px; border: 1px solid var(--color-line); font-size: 11px; color: var(--color-bright); }
.tl__x { display: inline-flex; padding: 2px; color: var(--color-dim); }
.tl__x:hover { color: var(--color-err); }
.tl__none { font-size: 11px; color: var(--color-dim); }
</style>
