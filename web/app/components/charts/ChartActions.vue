<script setup lang="ts">
// Chart card controls (V1 Task 9): version picker (`v3 ▾`), undo, type switch menu,
// and download (PNG for charts, CSV link carrying active sort for tables).
// Older answers show only a plain `vN` tag (plus download) with no live mutating controls.
// Menus teleport to <body> with viewport-clamped fixed positioning so they are never cut
// by card edges, even on the last card or at 360 px, with full keyboard navigation.
import { computed, nextTick, onBeforeUnmount, ref, watch } from "vue";
import type { ChartLineage } from "../../composables/useChartVersions";
import { useTheme } from "../../composables/useTheme";
import type { SwitchKind } from "../../lib/payload";

const SWITCH_LABELS: Record<SwitchKind, string> = {
  line: "Line",
  area: "Area",
  bar: "Bar",
  hbar: "Horizontal bar",
  table: "Table",
};

const BUSY_REASON = "Wait until the current run finishes";

const props = withDefaults(
  defineProps<{
    /** True on the newest answer holding this chart's lineage; false on earlier answers. */
    live?: boolean;
    /** Lineage from the Agent Server Store, or null if the chart has no Store record. */
    lineage?: ChartLineage | null;
    /** Version number shown as a plain tag on earlier answers (1-based). */
    versionTag?: number | null;
    /** Current chart kind (tables offer CSV instead of PNG). */
    kind?: string | null;
    /** Valid switch options from payload.switch. */
    switchOptions?: readonly SwitchKind[];
    /** True when the chart/table is ready to export. */
    ready?: boolean;
    /** True while a run is active in the thread: disables version, undo and type, keeps download. */
    busy?: boolean;
    /** True while a type switch request is in flight. */
    switching?: boolean;
    /** True while PNG export is in flight. */
    downloading?: boolean;
    /** True once the thread's Store version list has been read at least once (defaults true without Store). */
    versionsReady?: boolean;
    /** True while a Store version read is in flight. */
    versionsLoading?: boolean;
    /** Error when loading versions from the Store failed. */
    loadError?: string | null;
    /** Live CSV download URL for table charts (carries current committed sort). */
    csvHref?: string | null;
    /** Inline error message (e.g. "Couldn't save this version" or switch hint). */
    error?: string | null;
  }>(),
  {
    live: false,
    lineage: null,
    versionTag: null,
    kind: null,
    switchOptions: () => [],
    ready: false,
    busy: false,
    switching: false,
    downloading: false,
    versionsReady: true,
    versionsLoading: false,
    loadError: null,
    csvHref: null,
    error: null,
  },
);

const emit = defineEmits<{
  select: [chartId: string];
  undo: [];
  switch: [kind: SwitchKind];
  download: [];
  retryVersions: [];
}>();

const root = ref<HTMLElement | null>(null);
const versionBtn = ref<HTMLButtonElement | null>(null);
const undoBtn = ref<HTMLButtonElement | null>(null);
const typeBtn = ref<HTMLButtonElement | null>(null);
const pngBtn = ref<HTMLButtonElement | null>(null);
const retryBtn = ref<HTMLButtonElement | null>(null);
const csvLink = ref<HTMLAnchorElement | null>(null);
const menuEl = ref<HTMLElement | null>(null);

const openMenu = ref<"version" | "type" | null>(null);
const menuStyle = ref<Record<string, string>>({});
const menuTheme = ref<"light" | "night">("light");
const theme = useTheme();
let restoreFocusAfterSwitch = false;
let undoClicked = false;

const versions = computed(() => props.lineage?.versions ?? []);
const currentIndex = computed(() => {
  const lin = props.lineage;
  if (!lin) return -1;
  return lin.versions.findIndex((v) => v.chart_id === lin.selected);
});
const currentVersionNum = computed(() => (currentIndex.value >= 0 ? currentIndex.value + 1 : null));
const canUndo = computed(() => currentIndex.value > 0);
const showLiveVersions = computed(() => props.live && versions.value.length > 0 && currentVersionNum.value !== null);
const showStaticTag = computed(() => !props.live && props.versionTag !== null && props.versionTag > 0);
const showTypeMenu = computed(() => props.live && props.switchOptions.length > 0);
const isTable = computed(() => props.kind === "table");
const mutatingDisabled = computed(
  () => props.busy || props.switching || !props.versionsReady || props.versionsLoading,
);
const disabledReason = computed(() => {
  if (props.busy) return BUSY_REASON;
  if (props.switching) return "Switching chart type…";
  if (props.loadError) return props.loadError;
  if (!props.versionsReady || props.versionsLoading) return "Loading chart versions…";
  return undefined;
});

function activeTrigger(): HTMLButtonElement | null {
  return openMenu.value === "version" ? versionBtn.value : openMenu.value === "type" ? typeBtn.value : null;
}

function menuItems(): HTMLElement[] {
  if (!menuEl.value) return [];
  return [...menuEl.value.querySelectorAll<HTMLElement>('[role="menuitem"], [role="menuitemradio"]')];
}

function positionMenu(): void {
  const trigger = activeTrigger();
  const menu = menuEl.value;
  if (!trigger || !menu) return;
  const tr = trigger.getBoundingClientRect();
  const mr = menu.getBoundingClientRect();
  const vw = typeof window !== "undefined" ? window.innerWidth : 800;
  const vh = typeof window !== "undefined" ? window.innerHeight : 600;
  const margin = 8;
  const w = Math.min(mr.width || 220, Math.max(120, vw - margin * 2));
  const h = Math.min(mr.height || 180, Math.max(80, vh - margin * 2));

  let left = tr.left;
  if (left + w > vw - margin) left = vw - margin - w;
  if (left < margin) left = margin;

  let top = tr.bottom + 4;
  if (top + h > vh - margin && tr.top - 4 - h >= margin) {
    top = tr.top - 4 - h;
  } else if (top + h > vh - margin) {
    top = Math.max(margin, vh - margin - h);
  }

  menuStyle.value = {
    left: `${Math.round(left)}px`,
    top: `${Math.round(top)}px`,
    maxWidth: `${Math.max(120, vw - margin * 2)}px`,
    maxHeight: `${Math.max(80, vh - margin * 2)}px`,
  };
}

function closeMenu(returnFocus = false): void {
  const trigger = returnFocus ? activeTrigger() : null;
  openMenu.value = null;
  if (trigger) {
    void nextTick(() => trigger.focus());
  }
}

async function open(which: "version" | "type", focusEdge: "first" | "last" = "first"): Promise<void> {
  if (mutatingDisabled.value) return;
  if (openMenu.value === which) {
    closeMenu(false);
    return;
  }
  menuTheme.value = theme.themeAt(root.value ?? undefined);
  openMenu.value = which;
  await nextTick();
  positionMenu();
  const items = menuItems();
  if (items.length > 0) {
    const target = focusEdge === "last" ? items[items.length - 1] : items[0];
    target?.focus();
  }
}

function onTriggerKeydown(which: "version" | "type", e: KeyboardEvent): void {
  if (mutatingDisabled.value) return;
  if (e.key === "ArrowDown" || e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    void open(which, "first");
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    void open(which, "last");
  } else if (e.key === "Escape" && openMenu.value === which) {
    e.preventDefault();
    closeMenu(true);
  }
}

function onMenuKeydown(e: KeyboardEvent): void {
  const items = menuItems();
  if (!items.length) return;
  const idx = items.indexOf(document.activeElement as HTMLElement);
  if (e.key === "ArrowDown") {
    e.preventDefault();
    items[(idx + 1 + items.length) % items.length]?.focus();
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    items[(idx - 1 + items.length) % items.length]?.focus();
  } else if (e.key === "Home") {
    e.preventDefault();
    items[0]?.focus();
  } else if (e.key === "End") {
    e.preventDefault();
    items[items.length - 1]?.focus();
  } else if (e.key === "Escape") {
    e.preventDefault();
    closeMenu(true);
  } else if (e.key === "Tab") {
    // Focus trigger synchronously before browser Tab/Shift+Tab runs (no preventDefault),
    // so tabbing out of a teleported menu continues from the button in document order.
    activeTrigger()?.focus();
    openMenu.value = null;
  }
}

function chooseVersion(chartId: string): void {
  closeMenu(true);
  emit("select", chartId);
}

function focusFallbackControl(): void {
  if (typeBtn.value && !typeBtn.value.disabled) {
    typeBtn.value.focus();
  } else if (versionBtn.value && !versionBtn.value.disabled) {
    versionBtn.value.focus();
  } else if (csvLink.value) {
    csvLink.value.focus();
  } else if (pngBtn.value && !pngBtn.value.disabled) {
    pngBtn.value.focus();
  }
}

function chooseType(kind: SwitchKind): void {
  restoreFocusAfterSwitch = true;
  openMenu.value = null;
  emit("switch", kind);
}

function onUndoClick(): void {
  undoClicked = true;
  const reachingV1 = currentIndex.value === 1;
  emit("undo");
  if (reachingV1) {
    void nextTick(() => {
      undoClicked = false;
      if (versionBtn.value && !versionBtn.value.disabled) versionBtn.value.focus();
    });
  } else {
    void nextTick(() => {
      undoClicked = false;
    });
  }
}

let restoreFocusAfterRetry = false;
function onRetry(): void {
  restoreFocusAfterRetry = true;
  emit("retryVersions");
}

// The retry button goes away while the list loads. Afterwards focus returns to it if the
// read failed again, else to a control; not if the user has moved on meanwhile.
watch(
  () => props.versionsLoading,
  (now, was) => {
    if (!was || now || !restoreFocusAfterRetry) return;
    restoreFocusAfterRetry = false;
    void nextTick(() => {
      if (document.activeElement && document.activeElement !== document.body) return;
      if (retryBtn.value) retryBtn.value.focus();
      else focusFallbackControl();
    });
  },
);

watch(
  () => props.switching,
  (now, was) => {
    if (was && !now && restoreFocusAfterSwitch) {
      restoreFocusAfterSwitch = false;
      void nextTick(() => focusFallbackControl());
    }
  },
);

watch(
  canUndo,
  (can, could) => {
    if (could && !can && (undoClicked || (undoBtn.value && document.activeElement === undoBtn.value))) {
      void nextTick(() => {
        if (versionBtn.value && !versionBtn.value.disabled) versionBtn.value.focus();
      });
    }
  },
  { flush: "pre" },
);

watch(
  showTypeMenu,
  (shown, wasShown) => {
    if (wasShown && !shown && typeBtn.value && document.activeElement === typeBtn.value) {
      void nextTick(() => focusFallbackControl());
    }
  },
  { flush: "pre" },
);

function onDocumentPointerDown(e: Event): void {
  if (!openMenu.value) return;
  const target = e.target as Node | null;
  if (!target) return;
  if (menuEl.value?.contains(target) || versionBtn.value?.contains(target) || typeBtn.value?.contains(target)) {
    return;
  }
  closeMenu(false);
}

function onWindowViewportChange(): void {
  if (openMenu.value) positionMenu();
}

watch(openMenu, (next) => {
  if (typeof window === "undefined") return;
  if (next) {
    document.addEventListener("pointerdown", onDocumentPointerDown, true);
    window.addEventListener("resize", onWindowViewportChange, { passive: true });
    window.addEventListener("scroll", onWindowViewportChange, { passive: true, capture: true });
  } else {
    document.removeEventListener("pointerdown", onDocumentPointerDown, true);
    window.removeEventListener("resize", onWindowViewportChange);
    window.removeEventListener("scroll", onWindowViewportChange, true);
  }
});

watch(mutatingDisabled, (dis) => {
  if (dis && openMenu.value) closeMenu(false);
});

onBeforeUnmount(() => {
  if (typeof window === "undefined") return;
  document.removeEventListener("pointerdown", onDocumentPointerDown, true);
  window.removeEventListener("resize", onWindowViewportChange);
  window.removeEventListener("scroll", onWindowViewportChange, true);
});
</script>

<template>
  <div ref="root" class="chart-actions" data-part="chart-actions">
    <div class="chart-actions__bar">
      <template v-if="showLiveVersions">
        <button
          ref="versionBtn"
          type="button"
          class="chart-actions__btn"
          data-part="version-trigger"
          aria-haspopup="menu"
          :aria-expanded="openMenu === 'version' ? 'true' : 'false'"
          :aria-label="`Chart versions, currently version ${currentVersionNum}`"
          :disabled="mutatingDisabled"
          :title="disabledReason ?? 'Chart versions'"
          @click="open('version')"
          @keydown="onTriggerKeydown('version', $event)"
        >
          <span>v{{ currentVersionNum }}</span>
          <span class="chart-actions__caret" aria-hidden="true">▾</span>
        </button>

        <button
          ref="undoBtn"
          type="button"
          class="chart-actions__btn"
          data-part="undo"
          :disabled="mutatingDisabled || !canUndo"
          :title="disabledReason ?? (!canUndo ? 'Already at version 1' : 'Switch to previous version')"
          @click="onUndoClick"
        >
          Undo
        </button>
      </template>

      <span v-else-if="showStaticTag" class="chart-actions__tag" data-part="version-tag">
        v{{ versionTag }}
      </span>

      <button
        v-if="showTypeMenu"
        ref="typeBtn"
        type="button"
        class="chart-actions__btn"
        data-part="type-trigger"
        aria-haspopup="menu"
        :aria-expanded="openMenu === 'type' ? 'true' : 'false'"
        :disabled="mutatingDisabled"
        :title="disabledReason ?? 'Change chart type'"
        @click="open('type')"
        @keydown="onTriggerKeydown('type', $event)"
      >
        <span>{{ switching ? "Switching…" : "Type" }}</span>
        <span class="chart-actions__caret" aria-hidden="true">▾</span>
      </button>

      <template v-if="ready">
        <a
          v-if="isTable && csvHref"
          ref="csvLink"
          :href="csvHref"
          download
          class="chart-actions__btn chart-actions__link"
          data-part="download-csv"
          title="Download CSV"
        >
          CSV
        </a>
        <button
          v-else-if="!isTable"
          ref="pngBtn"
          type="button"
          class="chart-actions__btn"
          data-part="download-png"
          :disabled="downloading"
          :title="downloading ? 'Preparing PNG…' : 'Download PNG'"
          @click="emit('download')"
        >
          {{ downloading ? "Saving…" : "PNG" }}
        </button>
      </template>
    </div>

    <p v-if="live && loadError" class="chart-actions__error" role="alert" data-part="versions-load-error">
      <span>{{ loadError }}</span>
      <button
        ref="retryBtn"
        type="button"
        class="chart-actions__retry"
        data-part="retry-versions"
        @click="onRetry"
      >
        Try again
      </button>
    </p>
    <p v-if="error" class="chart-actions__error" role="alert" data-part="actions-error">
      {{ error }}
    </p>

    <Teleport to="body">
      <div
        v-if="openMenu === 'version'"
        ref="menuEl"
        class="chart-actions__menu"
        role="menu"
        aria-label="Chart versions"
        :data-theme="menuTheme"
        :style="menuStyle"
        @keydown="onMenuKeydown"
      >
        <button
          v-for="(v, idx) in versions"
          :key="`${idx}:${v.chart_id}`"
          type="button"
          class="chart-actions__item"
          role="menuitemradio"
          :aria-checked="v.chart_id === lineage?.selected ? 'true' : 'false'"
          @click="chooseVersion(v.chart_id)"
        >
          <span class="chart-actions__vnum">v{{ idx + 1 }}</span>
          <span class="chart-actions__vtitle">{{ v.title }}</span>
          <span class="chart-actions__vby">{{ v.by === "user" ? "you" : "agent" }}</span>
        </button>
      </div>

      <div
        v-else-if="openMenu === 'type'"
        ref="menuEl"
        class="chart-actions__menu chart-actions__menu--compact"
        role="menu"
        aria-label="Change chart type"
        :data-theme="menuTheme"
        :style="menuStyle"
        @keydown="onMenuKeydown"
      >
        <button
          v-for="opt in switchOptions"
          :key="opt"
          type="button"
          class="chart-actions__item chart-actions__item--type"
          role="menuitem"
          @click="chooseType(opt)"
        >
          {{ SWITCH_LABELS[opt] }}
        </button>
      </div>
    </Teleport>
  </div>
</template>

<style scoped>
.chart-actions {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}
.chart-actions__bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  min-height: 24px;
}
.chart-actions__btn {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 8px;
  border: var(--hair) solid var(--rule);
  border-radius: 6px;
  background: transparent;
  color: var(--ink);
  font-size: 12px;
  line-height: 1.4;
  text-decoration: none;
  cursor: pointer;
}
.chart-actions__btn:hover:not(:disabled) {
  border-color: var(--ink);
  background: var(--water-tint);
}
.chart-actions__btn:focus-visible {
  outline: 2px solid var(--water);
  outline-offset: 2px;
}
.chart-actions__btn:disabled {
  color: var(--ink-2);
  border-color: var(--rule);
  cursor: default;
}
.chart-actions__link {
  color: var(--water);
}
.chart-actions__caret {
  font-size: 10px;
  color: var(--ink-2);
}
.chart-actions__tag {
  display: inline-flex;
  align-items: center;
  padding: 2px 6px;
  border: var(--hair) solid var(--rule);
  border-radius: 6px;
  color: var(--ink-2);
  font-size: 12px;
  line-height: 1.4;
}
.chart-actions__error {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 8px;
  margin: 0;
  font-size: 12px;
  line-height: 1.4;
  color: var(--ink);
  overflow-wrap: anywhere;
}
.chart-actions__retry {
  padding: 1px 7px;
  border: var(--hair) solid var(--ink);
  border-radius: 6px;
  background: transparent;
  color: var(--ink);
  font-size: 11.5px;
  cursor: pointer;
}
.chart-actions__retry:hover {
  background: var(--water-tint);
}
.chart-actions__retry:focus-visible {
  outline: 2px solid var(--water);
  outline-offset: 2px;
}
</style>

<style>
.chart-actions__menu {
  position: fixed;
  z-index: 60;
  display: flex;
  flex-direction: column;
  min-width: 220px;
  padding: 4px;
  overflow-y: auto;
  background: var(--paper);
  color: var(--ink);
  border: var(--hair) solid var(--ink);
  border-radius: 6px;
  font-family: "Public Sans", system-ui, sans-serif;
  font-size: 12.5px;
  line-height: 1.4;
}
.chart-actions__menu--compact {
  min-width: 148px;
}
.chart-actions__item {
  display: grid;
  grid-template-columns: auto 1fr auto;
  align-items: baseline;
  gap: 8px;
  width: 100%;
  padding: 5px 8px;
  border: 0;
  border-radius: 4px;
  background: transparent;
  color: var(--ink);
  font: inherit;
  text-align: left;
  cursor: pointer;
}
.chart-actions__item--type {
  display: flex;
  justify-content: flex-start;
}
.chart-actions__item:hover,
.chart-actions__item:focus-visible {
  background: var(--water-tint);
  outline: none;
}
.chart-actions__item[aria-checked="true"] {
  background: var(--wood);
  font-weight: 600;
}
.chart-actions__vnum {
  color: var(--ink-2);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.chart-actions__vtitle {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.chart-actions__vby {
  color: var(--ink-2);
  font-size: 11.5px;
  white-space: nowrap;
}
</style>
