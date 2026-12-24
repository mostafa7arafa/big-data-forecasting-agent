<script setup lang="ts">
// A table's box: a wide table scrolls sideways in it, so the page never does. Only while
// the table overflows is the box a tab stop with a name, for scrolling from the keyboard;
// a table that fits adds nothing to the tab order.
import { onBeforeUnmount, onMounted, onUpdated, ref } from "vue";

const box = ref<HTMLElement | null>(null);
const scrolls = ref(false);
const measure = () => {
  if (box.value) scrolls.value = box.value.scrollWidth > box.value.clientWidth;
};

let ro: ResizeObserver | null = null;
onMounted(() => {
  measure();
  if (typeof ResizeObserver === "undefined" || !box.value) return;
  ro = new ResizeObserver(measure);
  ro.observe(box.value);
});
onUpdated(measure); // the table grew while the answer streams in
onBeforeUnmount(() => ro?.disconnect());
</script>

<template>
  <div
    ref="box"
    class="md__scroll"
    :tabindex="scrolls ? 0 : undefined"
    :role="scrolls ? 'group' : undefined"
    :aria-label="scrolls ? 'Table' : undefined"
  >
    <slot />
  </div>
</template>

<style scoped>
.md__scroll { max-width: 100%; overflow-x: auto; }
.md__scroll:focus-visible { outline-offset: -2px; }
</style>
