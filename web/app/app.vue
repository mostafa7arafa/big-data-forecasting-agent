<script setup lang="ts">
// The inline head script (nuxt.config.ts) sets data-theme before first paint;
// useTheme() takes over here and follows the system until the user picks a theme.
import { provide } from "vue";
import { useTheme } from "./composables/useTheme";
import { API_URL } from "./composables/useChart";

useTheme();
provide(API_URL, String(useRuntimeConfig().public.apiUrl));
</script>

<template>
  <NuxtPage />
</template>
