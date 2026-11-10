// https://nuxt.com/docs/api/configuration/nuxt-config
import { PALETTES, PALETTE_STORAGE_KEY } from './app/utils/palettes'

// Applies the saved palette before first paint, so a light palette never
// flashes dark. Ids are checked against the registry; anything else is ignored.
const paletteBoot = `(function(){try{var m=${JSON.stringify(
  Object.fromEntries(PALETTES.map((p) => [p.id, p.mode]))
)};var id=localStorage.getItem(${JSON.stringify(PALETTE_STORAGE_KEY)});if(!id||!m[id])return;var r=document.documentElement;r.setAttribute('data-palette',id);r.classList.remove('dark','light');r.classList.add(m[id]);}catch(e){}})()`

export default defineNuxtConfig({
  compatibilityDate: '2025-07-15',

  modules: ['@nuxt/ui', 'nuxt-charts'],

  css: ['~/assets/css/main.css'],

  app: {
    head: {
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

  // Env: NUXT_PUBLIC_API_BASE overrides at runtime
  runtimeConfig: {
    public: {
      apiBase: 'http://localhost:8010'
    }
  },

  typescript: {
    strict: true
  },

  devtools: { enabled: false }
})
