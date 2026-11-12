# stoptimes val web UI

Nuxt 4 frontend for the `stoptimes val` (formerly `etaval`) ETA validation platform. It talks to
the `stoptimes.val.api` FastAPI backend only through the REST + WebSocket contract in
`app/types/api.ts` / `app/composables/useApi.ts` / `app/composables/useRunStream.ts` —
nothing here names an agency, a file path, or a CLI command outside this README, so it
needs no changes as the rest of the toolkit (data/train/serve) is built out in later
phases.

## Prerequisites

- Node.js v20+ (developed on v24)
- pnpm 10 (pinned by `packageManager`; `corepack enable` provides it)
- The `stoptimes val` API backend (FastAPI), from this same uv workspace

## Quick start

### 1. Start the backend

From the repo root (the `stoptimes` uv workspace):

```bash
uv sync --group dev            # once, or `uv sync --extra val` from packages/cli
uv run --no-sync stoptimes val api
# → the val API listens on :8010 by default; the web default is the Studio API on :8020,
#   so either run the Studio API or set ETAVAL_API_PORT=8020 / NUXT_PUBLIC_API_BASE=http://localhost:8010
# → set ETAVAL_API_PORT to override (see packages/val/src/stoptimes/val/api/config.py)
```

### 2. Install frontend dependencies

```bash
cd web
pnpm install
```

### 3. Run the dev server

```bash
pnpm dev
# → http://localhost:3000
```

CORS on the backend already allows `http://localhost:3000`, so no proxy is needed.

### 4. Override the API base URL

The default API URL is `http://localhost:8020`.  
To point at a different host:

```bash
NUXT_PUBLIC_API_BASE=http://my-server:8020 pnpm dev
```

Or create a `.env` file:

```env
NUXT_PUBLIC_API_BASE=http://my-server:8020
```

## Build for production (static single-page app)

```bash
pnpm generate        # static site in .output/public (ssr: false)
pnpm preview         # serve it locally
pnpm typecheck
pnpm check:bundle    # fails if the shell exceeds 200 kB gzipped
pnpm gen:api         # API=http://localhost:8020 -> app/types/api.gen.ts (needs the API running)
```

## Project structure

```
web/
├── app/
│   ├── app.vue                  # Root component (UApp + top nav)
│   ├── types/
│   │   └── api.ts               # TypeScript interfaces matching backend contracts
│   ├── composables/
│   │   ├── useApi.ts            # Typed REST wrappers on one $fetch instance (ApiError)
│   │   ├── useJobStream.ts      # Job log/state WebSocket with offset-resume reconnect
│   │   └── useRunStream.ts      # WebSocket composable for live run streaming
│   └── pages/
│       ├── index.vue            # CONSOLE — create + watch runs
│       ├── explorer.vue         # EXPLORER — cross-filtered analytics
│       ├── telemetry.vue        # TELEMETRY — system health + event log
│       └── runs/
│           ├── index.vue        # LEADERBOARD — run history
│           └── [id].vue         # Run detail (live + done + error views)
├── nuxt.config.ts
├── package.json
└── README.md
```

## Design language

The UI is a dark ops-console (dense, monospace, sharp corners, green accent).
Four views mirror the Textual TUI: CONSOLE, LEADERBOARD, EXPLORER, TELEMETRY.
Theme tokens live in `app/assets/css/main.css` (`@theme` block) and dark mode is
forced via the top-level `colorMode` key in `nuxt.config.ts`.

The `runs/[id].vue` done view wires `@unovis/vue` charts (horizon-bucket bars,
convergence lines, head-to-head scatter, error-distribution histograms) through
the analytics components under `app/components/analytics/`. Both `@unovis/vue`
and `@unovis/ts` are installed.

## Accessibility

The bar is WCAG 2.2 AA.

- **Keyboard:** every control is reachable and shows one accent focus ring
  (`:focus-visible`). A skip link leads to `<main>`; after a route change focus moves to
  `<main>` and the page title is announced. Dialogs and slide-overs trap focus, close on
  Escape and return focus to the control that opened them. The single-key shortcuts
  (`g` then a letter, `?`) can be switched off in the keyboard dialog.
- **Contrast:** text is at least 4.5:1 on the panel, page and raised surfaces in all six
  palettes (the token pairs are the ones in `assets/css/main.css`). State always carries a
  word or icon next to its colour.
- **Charts:** each has an accessible name and a data table for screen readers (the library's
  own, or the one in `GapLineChart`); the error scatter has a list of the largest misses as
  the keyboard route to its click-to-trace.
- **Motion:** `prefers-reduced-motion` stops animation and the palette cross-fade.
- **Size:** the layout holds at 400 px width and 200% zoom; targets are at least 24 px.
