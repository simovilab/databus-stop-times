// A line buffer for job logs. Chunks arrive at arbitrary byte boundaries, so a
// chunk may end mid-line; the last line stays open until its newline arrives.
// Mutable on purpose: a log can reach hundreds of thousands of lines, and
// copying the array on every chunk would make the pane O(n²). Consumers watch
// `version` (bumped by the owner) rather than the array itself.

// CSI / OSC escape sequences (colours, cursor moves) that a terminal would eat.
const ANSI = /\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])/g
// An escape sequence cut off at the end of a chunk.
const PARTIAL_ANSI = /\x1b(?:\[[0-?]*[ -/]*|\][^\x07\x1b]*)?$/

export class LogLines {
  private lines: string[] = ['']
  private carry = ''

  /** Append raw text; returns the number of lines after the append. */
  append(text: string): number {
    if (!text) return this.count
    let raw = this.carry + text
    this.carry = ''
    const cut = raw.match(PARTIAL_ANSI)
    if (cut && cut.index !== undefined) {
      this.carry = raw.slice(cut.index)
      raw = raw.slice(0, cut.index)
    }
    const parts = raw.replace(ANSI, '').split('\n')
    const last = this.lines.length - 1
    this.lines[last] = (this.lines[last] ?? '') + (parts[0] ?? '')
    for (let i = 1; i < parts.length; i++) this.lines.push(parts[i]!)
    return this.count
  }

  /** Complete lines plus the open last line, if it has any text. */
  get count(): number {
    const n = this.lines.length
    return n > 1 && this.lines[n - 1] === '' ? n - 1 : n === 1 && this.lines[0] === '' ? 0 : n
  }

  /** Line `i` as a terminal would show it: CRLF trimmed, carriage-return overwrites applied. */
  line(i: number): string {
    let s = this.lines[i] ?? ''
    if (s.endsWith('\r')) s = s.slice(0, -1)
    const cr = s.lastIndexOf('\r')
    return cr >= 0 ? s.slice(cr + 1) : s
  }

  /** Every line joined, for copying. */
  text(): string {
    return Array.from({ length: this.count }, (_, i) => this.line(i)).join('\n')
  }

  clear(): void {
    this.lines = ['']
    this.carry = ''
  }
}
