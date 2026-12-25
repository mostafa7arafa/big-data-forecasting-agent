import { fileURLToPath } from "node:url";

// Client-side only dashboard. One backend (the LangGraph Agent Server), set by
// NUXT_PUBLIC_API_URL. Lab pages (/lab/*) render only when NUXT_PUBLIC_LAB=1.

// Applies the stored theme (or the system's) to <html> before first paint, so night
// users never see a light flash. Same rules as app/composables/useTheme.ts.
const THEME_BOOT = `(function(){var t=null;try{t=localStorage.getItem("analyst.theme")}catch(e){}if(t!=="light"&&t!=="night"){t=window.matchMedia&&matchMedia("(prefers-color-scheme: dark)").matches?"night":"light"}document.documentElement.setAttribute("data-theme",t)})()`;

export default defineNuxtConfig({
  compatibilityDate: "2026-11-01",
  ssr: false,
  devtools: { enabled: false },
  telemetry: false,
  css: [
    "@fontsource/public-sans/400.css",
    "@fontsource/public-sans/500.css",
    "@fontsource/public-sans/600.css",
    "@fontsource/public-sans/700.css",
    "~/assets/tokens.css",
    "~/assets/base.css",
    "uplot/dist/uPlot.min.css",
    "~/assets/charts.css",
  ],
  app: {
    head: {
      title: "Analyst",
      htmlAttrs: { lang: "en" },
      script: [{ innerHTML: THEME_BOOT, tagPosition: "head" }],
    },
  },
  runtimeConfig: {
    public: {
      apiUrl: "http://127.0.0.1:2024",
      lab: false,
    },
  },
  typescript: { strict: true },
  // The lab gallery reads the backend's chart fixtures in place (../tests/fixtures/charts).
  vite: {
    server: { fs: { allow: [fileURLToPath(new URL("..", import.meta.url))] } },
    // Pre-bundled up front: discovered at runtime, Vite reloads the page mid-session.
    optimizeDeps: { include: ["@langchain/langgraph-sdk", "@langchain/vue", "d3-geo", "d3-scale", "markdown-it", "uplot"] },
  },
});
