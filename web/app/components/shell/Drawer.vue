<script setup lang="ts">
// A shell column that becomes a toggled overlay on narrow screens (below 1100px).
// Wide: it is a plain grid column and `open` is ignored. Narrow: it slides in from
// its side over a scrim, Escape or the scrim closes it, and while closed it is inert
// (out of the tab order and the accessibility tree).
import { nextTick, ref, watch } from "vue";

defineOptions({ inheritAttrs: false });

const props = defineProps<{ side: "left" | "right"; open: boolean; narrow: boolean; label: string; id?: string }>();
const emit = defineEmits<{ close: [] }>();

const panel = ref<HTMLElement | null>(null);

watch(
  () => props.narrow && props.open,
  async (shown) => {
    if (!shown) return;
    await nextTick();
    panel.value?.focus({ preventScroll: true });
  },
);
</script>

<template>
  <div v-if="narrow && open" class="drawer-scrim" aria-hidden="true" @click="emit('close')" />
  <aside
    v-bind="$attrs"
    :id="id"
    ref="panel"
    class="drawer"
    :data-side="side"
    :data-narrow="narrow || undefined"
    :data-open="open || undefined"
    :aria-label="label"
    :inert="narrow && !open"
    :tabindex="narrow ? -1 : undefined"
    @keydown.esc="narrow && emit('close')"
  >
    <slot />
  </aside>
</template>

<style scoped>
.drawer {
  position: relative;
  min-height: 0;
  display: flex;
  flex-direction: column;
  background: var(--paper);
  outline: none;
}
.drawer[data-narrow] {
  position: fixed;
  z-index: 20;
  top: var(--module);
  bottom: 0;
  max-width: calc(100vw - var(--module));
  visibility: hidden;
  transition: transform 220ms cubic-bezier(0.16, 1, 0.3, 1), visibility 0s linear 220ms;
}
.drawer[data-narrow][data-side="left"] { left: 0; transform: translateX(-100%); border-right: var(--hair) solid var(--ink); }
.drawer[data-narrow][data-side="right"] { right: 0; transform: translateX(100%); border-left: var(--hair) solid var(--ink); }
.drawer[data-narrow][data-open] {
  visibility: visible;
  transform: none;
  transition: transform 220ms cubic-bezier(0.16, 1, 0.3, 1), visibility 0s;
}
.drawer-scrim {
  position: fixed;
  z-index: 19;
  inset: var(--module) 0 0 0;
  background: color-mix(in srgb, var(--paper) 72%, transparent);
}
</style>
