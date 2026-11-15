import vue from "@vitejs/plugin-vue";
import { defineConfig } from "vitest/config";

// Unit tests run in node; component tests opt into happy-dom with a
// `// @vitest-environment happy-dom` comment. Components import from "vue"
// explicitly, so they need no Nuxt auto-imports here.
export default defineConfig({
  plugins: [vue()],
  test: {
    include: ["tests/unit/**/*.test.ts"],
    environment: "node",
  },
});
