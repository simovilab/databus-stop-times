# Stoptimes Studio web app

Nuxt 4 single-page app (Nuxt UI, `nuxt-charts`) for Stoptimes Studio, the web front end of
`stoptimes studio api` (design: `docs/UI_DESIGN.md`). It also contains the validation pages
that used to be the `stoptimes val` web UI. It talks to the API only through the REST and
WebSocket contract in `app/types/api.ts`, `app/composables/useApi.ts`, `useJobStream.ts` and
`useRunStream.ts`.

Six sections, in the order of the nav (`app/utils/sections.ts`):

| Section | What it is |
|---|---|
| Overview | Tiles for data, training, models and the latest validation result |
| Data | Catalog and coverage, diagnosis, building arrivals and frames, recorders, agencies (create, edit, check a feed), static GTFS by path, upload or URL |
| Train | Saved experiments, the experiment builder, training runs |
| Models | Registry, model cards, pins, promote and rollback |
| Validate | Live and replay runs, leaderboard, results explorer, telemetry |
| Jobs | Every long-running action, with logs and progress |

## Prerequisites

- Node.js v20+ (developed on v24)
- pnpm 10 (pinned by `packageManager`; `corepack enable` provides it)
- A backend from this same uv workspace (below)

## Quick start

### 1. Start the backend

From the repo root:

```bash
uv sync --group dev
uv run --no-sync stoptimes studio api
# -> Studio API on http://127.0.0.1:8020 (STUDIO_HOST, STUDIO_PORT)
```

To use only the Validate pages against the standalone val API instead:

```bash
uv run --no-sync stoptimes val api
# -> http://localhost:8010 (ETAVAL_API_PORT)
NUXT_PUBLIC_API_BASE=http://localhost:8010 pnpm dev   # from web/
```

The Data, Train, Models and Jobs sections need the Studio API. In hosted mode
(`STUDIO_TOKENS_FILE` set) the app asks for a bearer token, which it keeps in
`sessionStorage` only.

### 2. Install and run

```bash
cd web
pnpm install
pnpm dev
# -> http://localhost:3000
```

Both APIs allow `http://localhost:3000` by default, so no proxy is needed.

### 3. Point at another host

The default API URL is `http://localhost:8020`.

```bash
NUXT_PUBLIC_API_BASE=http://my-server:8020 pnpm dev
```

Or put `NUXT_PUBLIC_API_BASE=...` in a `.env` file.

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
│   ├── app.vue, app.config.ts
│   ├── layouts/default.vue      # Shell: section nav, job indicator, palette picker
│   ├── pages/                   # index (Overview), data/, train/, models/, jobs/,
│   │                            # validate/ (runs, explorer, telemetry); /runs,
│   │                            # /explorer, /telemetry redirect into validate/
│   ├── components/              # shell, overview, data, train, models, jobs, analytics, ...
│   ├── composables/             # useApi, useSession, useJobStream, useRunStream, ...
│   ├── utils/                   # sections.ts, palettes.ts, formatting helpers
│   ├── types/                   # api.ts (hand-written), api.gen.ts (pnpm gen:api)
│   └── assets/css/main.css      # Theme tokens, one [data-palette] block per palette
├── scripts/check-bundle.mjs
├── nuxt.config.ts
└── package.json
```

## Design language

Dense, monospace, sharp corners, one accent colour. There are six palettes, three dark and
three light: Signal (the default), Graphite, Nocturne, Sage, Paper and Porcelain. The
picker is in the shell; the choice is kept in `localStorage`. The ids are in
`app/utils/palettes.ts` and the colours in `app/assets/css/main.css`. Charts use
`nuxt-charts` and its `vccs` primitives (`app/components/analytics/`).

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
