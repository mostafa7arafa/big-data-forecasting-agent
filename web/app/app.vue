<script setup lang="ts">
// The inline head script (nuxt.config.ts) sets data-theme before first paint;
// useTheme() takes over here and follows the system until the user picks a theme.
import { useTheme } from "./composables/useTheme";

useTheme();
</script>

<template>
  <NuxtPage />
</template>
