<script setup lang="ts">
// Shown in place of the page when the API answers 401. Never appears in local mode.
const { signIn } = useSession()

const value = ref('')
const error = ref<string | null>(null)
const busy = ref(false)
const input = ref<HTMLInputElement | null>(null)

onMounted(() => input.value?.focus())

async function submit() {
  if (!value.value.trim() || busy.value) return
  busy.value = true
  error.value = null
  const res = await signIn(value.value)
  busy.value = false
  if (res.ok) {
    value.value = ''
  } else {
    error.value = res.message
    nextTick(() => input.value?.select())
  }
}
</script>

<template>
  <main class="si">
    <form class="si__card" novalidate @submit.prevent="submit">
      <p class="si__brand">stoptimes<span class="text-dim">://</span>studio</p>
      <h1 class="si__title">Enter access token</h1>
      <p class="si__lede">This Studio is shared. Tokens come from whoever runs the server.</p>

      <label for="si-token" class="field-label">Access token</label>
      <input
        id="si-token"
        ref="input"
        v-model="value"
        type="password"
        name="token"
        class="si__input"
        autocomplete="off"
        autocapitalize="off"
        spellcheck="false"
        :aria-invalid="error ? 'true' : undefined"
        :aria-describedby="error ? 'si-error' : undefined"
      >
      <p v-if="error" id="si-error" class="si__err" role="alert">{{ error }}</p>

      <UButton type="submit" label="Sign in" size="sm" block class="mt-4" :loading="busy" :disabled="!value.trim()" />
      <p class="si__foot">The token is kept in this tab only and forgotten when the tab closes.</p>
    </form>
  </main>
</template>

<style scoped>
.si { min-height: 100vh; display: grid; place-items: center; padding: 24px 16px; background: var(--color-void); }
.si__card {
  width: 100%; max-width: 380px; padding: 28px 24px 22px;
  background: var(--color-panel); border: 1px solid var(--color-line);
  box-shadow: inset 0 2px 0 var(--color-accent);
}
.si__brand { font-size: 12px; font-weight: 700; letter-spacing: 0.04em; color: var(--color-bright); }
.si__title { margin-top: 22px; font-size: 16px; font-weight: 600; color: var(--color-bright); }
.si__lede { margin: 6px 0 20px; font-size: 11px; line-height: 1.65; color: var(--color-main); }
.si__input {
  width: 100%; height: 32px; padding: 0 10px;
  background: var(--color-void); color: var(--color-bright);
  border: 1px solid var(--color-line); font-size: 12px; letter-spacing: 0.08em;
  transition: border-color 0.15s;
}
.si__input:hover { border-color: var(--color-ref); }
.si__input:focus-visible { outline: 1px solid var(--color-accent); outline-offset: -1px; border-color: var(--color-accent); }
.si__input[aria-invalid="true"] { border-color: var(--color-err); }
.si__err { margin-top: 6px; font-size: 11px; color: var(--color-err); }
.si__foot { margin-top: 14px; font-size: 10px; line-height: 1.6; color: var(--color-dim); }
</style>
