// Maps a 422 `detail` from POST /api/jobs onto form fields.
// The server sends either FastAPI/pydantic errors ({loc, msg}[]) or a string
// such as "archive: no registered dataset named 'x'".

export interface FormErrors {
  /** Field name -> messages for that field. */
  fields: Readonly<Record<string, readonly string[]>>
  /** Messages that belong to no single field. */
  general: readonly string[]
}

const WRAPPERS = new Set(['body', 'config', 'query', 'path'])

function fieldOf(loc: unknown, known: readonly string[]): string | null {
  if (!Array.isArray(loc)) return null
  const parts = loc.filter((p) => !WRAPPERS.has(String(p)))
  const first = parts[0]
  return typeof first === 'string' && known.includes(first) ? first : null
}

function add(map: Record<string, string[]>, key: string, msg: string): Record<string, string[]> {
  return { ...map, [key]: [...(map[key] ?? []), msg] }
}

export function toFormErrors(detail: unknown, known: readonly string[]): FormErrors {
  let fields: Record<string, string[]> = {}
  const general: string[] = []

  if (typeof detail === 'string') {
    const m = detail.match(/^([A-Za-z_]+):\s*(.+)$/s)
    if (m && known.includes(m[1]!)) fields = add(fields, m[1]!, m[2]!)
    else general.push(detail)
  } else if (Array.isArray(detail)) {
    for (const item of detail) {
      const e = item as { loc?: unknown; msg?: unknown }
      const msg = typeof e?.msg === 'string' ? e.msg : JSON.stringify(item)
      const field = fieldOf(e?.loc, known)
      if (field) fields = add(fields, field, msg)
      else general.push(Array.isArray(e?.loc) && e.loc.length ? `${e.loc.join('.')}: ${msg}` : msg)
    }
  } else if (detail != null) {
    general.push(JSON.stringify(detail))
  }
  return { fields, general }
}
