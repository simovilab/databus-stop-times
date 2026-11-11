import type { Me } from '~/types/api'
import { TOKEN_PATTERN, WS_BEARER_SUBPROTOCOL, WS_UNAUTHORIZED_CLOSE } from '~/types/api'
import { ApiError } from '~/composables/useApi'

// The access token lives in sessionStorage only: it is gone when the tab closes,
// it is never sent as a cookie and never appears in a URL (docs/UI_DESIGN.md §5).
const TOKEN_KEY = 'stoptimes-studio:token'

function readStored(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_KEY)
  } catch {
    return null
  }
}

function writeStored(value: string | null): void {
  try {
    if (value) sessionStorage.setItem(TOKEN_KEY, value)
    else sessionStorage.removeItem(TOKEN_KEY)
  } catch {
    /* storage blocked: the token then lasts until reload */
  }
}

/** Shared session state. useApi and the WebSocket composables read it directly. */
export function sessionState() {
  return {
    token: useState<string | null>('session-token', () => (import.meta.client ? readStored() : null)),
    me: useState<Me | null>('session-me', () => null),
    /** true once the server answered 401: the sign-in screen replaces the page. */
    locked: useState<boolean>('session-locked', () => false)
  }
}

export type SignInResult = { ok: true } | { ok: false; message: string }

/**
 * Who is using Studio and what they may do. In local mode the server answers
 * `/api/me` without a token and the caller is an operator; nothing here shows.
 */
export function useSession() {
  const { token, me, locked } = sessionState()
  const api = useApi()

  const isTokenMode = computed(() => me.value?.auth === 'token' || token.value !== null)
  const isOperator = computed(() => me.value?.role === 'operator')
  /** Only true once the server has said so; while unknown, actions stay offered. */
  const isViewer = computed(() => me.value?.role === 'viewer')

  async function load(): Promise<void> {
    try {
      me.value = await api.getMe()
      locked.value = false
    } catch {
      /* 401 locks via useApi; an offline API is shown by the status light */
    }
  }

  async function signIn(raw: string): Promise<SignInResult> {
    const candidate = raw.trim()
    if (!TOKEN_PATTERN.test(candidate)) {
      return { ok: false, message: 'That does not look like an access token. Tokens are 24 to 128 letters, digits, dashes or underscores.' }
    }
    const previous = token.value
    token.value = candidate
    try {
      me.value = await api.getMe()
    } catch (e) {
      token.value = previous
      if (e instanceof ApiError && e.status === 401) return { ok: false, message: 'This token was not accepted.' }
      return { ok: false, message: e instanceof ApiError ? e.message : 'Could not reach the Studio API.' }
    }
    writeStored(candidate)
    locked.value = false
    await refreshNuxtData()
    return { ok: true }
  }

  function signOut(): void {
    writeStored(null)
    token.value = null
    me.value = null
    clearNuxtData()
    locked.value = true
  }

  return { token, me, locked, isTokenMode, isOperator, isViewer, load, signIn, signOut }
}

/**
 * Subprotocols for a WebSocket in token mode: browsers cannot set headers, so the
 * token travels as the second offered subprotocol and the server answers with the
 * marker. Undefined in local mode (offering a protocol the server does not echo
 * would fail the handshake).
 */
export function wsProtocols(): string[] | undefined {
  const { token } = sessionState()
  return token.value ? [WS_BEARER_SUBPROTOCOL, token.value] : undefined
}

/** Call from a WebSocket's close handler; true when the token was refused. */
export function lockOnWsClose(code: number): boolean {
  if (code !== WS_UNAUTHORIZED_CLOSE) return false
  sessionState().locked.value = true
  return true
}
