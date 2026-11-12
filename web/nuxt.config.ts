// https://nuxt.com/docs/api/configuration/nuxt-config
import { PALETTES, PALETTE_STORAGE_KEY } from './app/utils/palettes'

// Applies the saved palette before first paint, so a light palette never
// flashes dark. Ids are checked against the registry; anything else is ignored.
const paletteBoot = `(function(){try{var m=${JSON.stringify(
  Object.fromEntries(PALETTES.map((p) => [p.id, p.mode]))
)};var id=localStorage.getItem(${JSON.stringify(PALETTE_STORAGE_KEY)});if(!id||!m[id])return;var r=document.documentElement;r.setAttribute('data-palette',id);r.classList.remove('dark','light');r.classList.add(m[id]);}catch(e){}})()`

export default defineNuxtConfig({
  compatibilityDate: '2025-07-15',

  // Static single-page app (docs/UI_DESIGN.md §7a): `nuxt generate` emits index.html + assets,
  // served by the Studio API. No Node server, nothing to prerender.
  ssr: false,

  modules: ['@nuxt/ui', 'nuxt-charts'],

  // Register only the chart components the app uses, so the unused ones (maps ship
  // a ~130 kB country table) never enter the build. Add names here when a screen needs more.
  nuxtCharts: {
    include: ['AreaChart', 'BarChart', 'BubbleChart', 'DonutChart', 'LineChart']
  },

  css: ['~/assets/css/main.css'],

  app: {
    head: {
      htmlAttrs: { lang: 'en' },
      script: [{ innerHTML: paletteBoot, tagPosition: 'head', tagPriority: 'critical' }]
    }
  },

  // Default is dark (the Signal palette); usePalette switches it with the palette.
  colorMode: {
    preference: 'dark',
    fallback: 'dark'
  },

  // System mono font is used everywhere; @nuxt/fonts would otherwise need network access
  fonts: false,

  // Studio API. Env: NUXT_PUBLIC_API_BASE overrides it (at build/generate time for the
  // static build; runtime override applies via window.__NUXT__ only if the host rewrites it).
  runtimeConfig: {
    public: {
      apiBase: 'http://localhost:8020'
    }
  },

  typescript: {
    strict: true
  },

  devtools: { enabled: false }
})
