// Client-side only dashboard. One backend (the LangGraph Agent Server), set by
// NUXT_PUBLIC_API_URL. Lab pages (/lab/*) render only when NUXT_PUBLIC_LAB=1.
export default defineNuxtConfig({
  compatibilityDate: "2026-11-01",
  ssr: false,
  devtools: { enabled: false },
  telemetry: false,
  runtimeConfig: {
    public: {
      apiUrl: "http://127.0.0.1:2024",
      lab: false,
    },
  },
  typescript: { strict: true },
});
