<script setup lang="ts">
// Graticule ticks along a panel edge, like the neatline ticks of a map sheet: a
// short tick every module (--module, 48px) and a longer one every fifth module,
// counted from the panel's top so the ticks land on the module grid.
withDefaults(defineProps<{ edge?: "left" | "right" }>(), { edge: "left" });
</script>

<template>
  <div class="graticule" :data-edge="edge" aria-hidden="true" />
</template>

<style scoped>
.graticule {
  --tick: linear-gradient(to bottom, var(--ink) 0 var(--hair), transparent var(--hair));
  position: absolute;
  top: 0;
  bottom: 0;
  left: 0;
  width: 9px;
  pointer-events: none;
  background-image: var(--tick), var(--tick);
  background-size: 5px var(--module), 9px calc(var(--module) * 5);
  background-repeat: repeat-y;
  background-position: left top;
}
.graticule[data-edge="right"] {
  left: auto;
  right: 0;
  background-position: right top;
}
</style>
