<script setup lang="ts">
// The workspace sheet: a 48px title strip over three columns — the 240px thread
// rail (background tray at its foot), the chat with its input pinned at the bottom,
// and the 420px run trace. Below 1100px the rail and the trace become drawers
// opened from the top bar.
//
// Slots: #context (top bar), #rail, #rail-foot, #main, #composer, #trace.
import { nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import Drawer from "./Drawer.vue";
import TopBar from "./TopBar.vue";

defineProps<{ dataset: string | null; cutoff: string | null; model: string | null }>();

const NARROW = "(max-width: 1099.98px)";
const narrow = ref(false);
const railOpen = ref(false);
const traceOpen = ref(false);

let media: MediaQueryList | null = null;
const onMedia = () => {
  narrow.value = media?.matches ?? false;
  if (!narrow.value) railOpen.value = traceOpen.value = false;
};

onMounted(() => {
  media = window.matchMedia(NARROW);
  onMedia();
  media.addEventListener("change", onMedia);
});
onBeforeUnmount(() => media?.removeEventListener("change", onMedia));

function toggleRail() {
  railOpen.value = !railOpen.value;
  if (railOpen.value) traceOpen.value = false;
}
function toggleTrace() {
  traceOpen.value = !traceOpen.value;
  if (traceOpen.value) railOpen.value = false;
}

// When a drawer closes, focus returns to the button that opens it.
watch([railOpen, traceOpen], async ([rail, trace], [wasRail, wasTrace]) => {
  if (!narrow.value) return;
  await nextTick();
  const id = wasRail && !rail ? "thread-rail" : wasTrace && !trace ? "run-trace" : null;
  if (id) document.querySelector<HTMLElement>(`[aria-controls="${id}"]`)?.focus();
});
</script>

<template>
  <div class="workspace" :data-narrow="narrow || undefined">
    <TopBar
      :dataset="dataset"
      :cutoff="cutoff"
      :model="model"
      :narrow="narrow"
      :rail-open="railOpen"
      :trace-open="traceOpen"
      @toggle-rail="toggleRail"
      @toggle-trace="toggleTrace"
    >
      <template v-if="$slots.context" #context><slot name="context" /></template>
    </TopBar>

    <div class="workspace__sheet">
      <Drawer
        id="thread-rail"
        class="workspace__rail"
        side="left"
        label="Threads and background tasks"
        :open="railOpen"
        :narrow="narrow"
        @close="railOpen = false"
      >
        <div class="workspace__rail-body"><slot name="rail" /></div>
        <div class="workspace__rail-foot"><slot name="rail-foot" /></div>
      </Drawer>

      <main class="workspace__main">
        <div class="workspace__chat"><slot name="main" /></div>
        <div class="workspace__composer"><slot name="composer" /></div>
      </main>

      <Drawer
        id="run-trace"
        class="workspace__trace"
        side="right"
        label="Run trace"
        :open="traceOpen"
        :narrow="narrow"
        @close="traceOpen = false"
      >
        <slot name="trace" />
      </Drawer>
    </div>
  </div>
</template>

<style scoped>
.workspace {
  height: 100vh;
  height: 100dvh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
.workspace__sheet {
  flex: 1;
  min-height: 0;
  display: grid;
  grid-template-columns: 240px minmax(0, 1fr) 420px;
}
.workspace[data-narrow] .workspace__sheet { grid-template-columns: minmax(0, 1fr); }

/* Drawer renders two roots (scrim and panel), so the class reaches the panel
   through $attrs without this component's scope id: hence :deep. */
.workspace__sheet :deep(.workspace__rail) { width: 240px; border-right: var(--hair) solid var(--rule); }
.workspace__rail-body { flex: 1; min-height: 0; overflow-y: auto; padding: 16px; }
.workspace__rail-foot { flex: none; padding: 0 16px 16px; }

.workspace__sheet :deep(.workspace__trace) { width: 420px; overflow-y: auto; border-left: var(--hair) solid var(--rule); }

.workspace__main { min-width: 0; min-height: 0; display: flex; flex-direction: column; }
.workspace__chat { flex: 1; min-height: 0; overflow-y: auto; padding: 22px 36px; scrollbar-gutter: stable; }
.workspace__composer { flex: none; padding: 0 36px 20px; }

@media (max-width: 720px) {
  .workspace__chat { padding: 16px; }
  .workspace__composer { padding: 0 16px 16px; }
}
</style>
