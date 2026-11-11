<script setup lang="ts">
// Who is signed in, in token mode only: name · role, and sign out.
const { me, isTokenMode, signOut } = useSession()
</script>

<template>
  <span v-if="me && isTokenMode" class="sb">
    <span class="sb__who" :title="`Signed in as ${me.name}, ${me.role}`">
      <span class="text-main">{{ me.name }}</span><span class="text-dim" aria-hidden="true"> · </span><span>{{ me.role }}</span>
    </span>
    <button type="button" class="sb__out" @click="signOut">Sign out</button>
  </span>
</template>

<style scoped>
.sb { display: inline-flex; align-items: center; gap: 8px; font-size: 11px; color: var(--color-dim); white-space: nowrap; }
.sb__who { max-width: 22ch; overflow: hidden; text-overflow: ellipsis; }
.sb__out { color: var(--color-dim); padding: 0 2px; }
.sb__out:hover { color: var(--color-main); text-decoration: underline; text-underline-offset: 3px; }
@media (max-width: 520px) { .sb__who { display: none; } }
</style>
