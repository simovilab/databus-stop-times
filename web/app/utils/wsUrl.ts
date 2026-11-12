/**
 * An absolute ws: or wss: URL for an API path. `apiBase` is an absolute http(s) URL, or empty /
 * a path when Studio serves the built app from its own origin; a relative base is resolved
 * against the page's location, since `new WebSocket()` refuses relative URLs.
 */
export function wsUrl(apiBase: string, path: string, here: string = globalThis.location?.href ?? 'http://localhost/'): string {
  const url = new URL(`${apiBase.replace(/\/+$/, '')}${path}`, here)
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
  return url.toString()
}
