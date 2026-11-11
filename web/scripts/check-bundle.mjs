#!/usr/bin/env node
// Bundle budget check for the static build (docs/UI_DESIGN.md §7a).
// Usage: node scripts/check-bundle.mjs [outDir] ; env BUNDLE_BUDGET_KB (default 200).
// "Shell" = the entry chunk plus every JS file index.html modulepreloads, gzipped. Per-route chunks are listed for information.
import { readFileSync, readdirSync, existsSync } from 'node:fs'
import { gzipSync } from 'node:zlib'
import { join } from 'node:path'

const outDir = process.argv[2] ?? '.output/public'
const budgetKb = Number(process.env.BUNDLE_BUDGET_KB ?? 200)
const nuxtDir = join(outDir, '_nuxt')

if (!existsSync(join(outDir, 'index.html'))) {
  console.error(`check-bundle: ${outDir}/index.html not found. Run "pnpm generate" first.`)
  process.exit(2)
}

const gz = (file) => gzipSync(readFileSync(join(nuxtDir, file))).length
const kb = (n) => (n / 1024).toFixed(1).padStart(8) + ' kB'

const html = readFileSync(join(outDir, 'index.html'), 'utf8')
// Only render-blocking/eager JS counts: the #entry import map, <script src> and
// <link rel="modulepreload">. <link rel="prefetch"> chunks load at idle time.
const eager = [
  ...html.matchAll(/"#entry":"\/_nuxt\/([^"]+\.js)"/g),
  ...html.matchAll(/<script[^>]*\ssrc="\/?_nuxt\/([^"]+\.js)"/g),
  ...html.matchAll(/<link[^>]*rel="modulepreload"[^>]*href="\/?_nuxt\/([^"]+\.js)"/g)
].map((m) => m[1])
const shell = [...new Set(eager)]
if (shell.length === 0) {
  console.error('check-bundle: no _nuxt JS referenced from index.html')
  process.exit(2)
}

const all = readdirSync(nuxtDir).filter((f) => f.endsWith('.js'))
const shellSet = new Set(shell)
const shellTotal = shell.reduce((n, f) => n + gz(f), 0)

console.log('Shell (loaded by index.html), gzipped:')
for (const f of shell) console.log(`  ${kb(gz(f))}  ${f}`)
console.log(`  ${kb(shellTotal)}  TOTAL (budget ${budgetKb} kB)\n`)

console.log('Other JS chunks (lazy), gzipped, largest first:')
all
  .filter((f) => !shellSet.has(f))
  .map((f) => [f, gz(f)])
  .sort((a, b) => b[1] - a[1])
  .slice(0, 25)
  .forEach(([f, n]) => console.log(`  ${kb(n)}  ${f}`))

if (shellTotal > budgetKb * 1024) {
  console.error(`\ncheck-bundle: shell is ${(shellTotal / 1024).toFixed(1)} kB gzipped, over the ${budgetKb} kB budget`)
  process.exit(1)
}
console.log('\ncheck-bundle: OK')
