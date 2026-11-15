// Theme state for the Survey Sheet (Plan W2 Task 4). One theme for the whole page,
// kept on <html data-theme>, stored in localStorage under "analyst.theme" and,
// until the user picks one, following prefers-color-scheme. The inline script in
// nuxt.config.ts applies the same choice before first paint; this module takes over
// from there. Charts subscribe with onChange() and redraw with tokens().
import { readonly, ref, type Ref } from "vue";

export type ThemeName = "light" | "night";

export const THEME_KEY = "analyst.theme";

export const TOKEN_NAMES: readonly string[] = [
  "--paper", "--ink", "--ink-2", "--contour", "--water", "--water-tint", "--wood", "--red", "--rule",
  ...Array.from({ length: 6 }, (_, i) => `--cat-${i + 1}`),
  ...Array.from({ length: 9 }, (_, i) => `--seq-${i}`),
];

type Listener = (theme: ThemeName) => void;

const isTheme = (v: unknown): v is ThemeName => v === "light" || v === "night";

function stored(): ThemeName | null {
  try {
    const v = window.localStorage.getItem(THEME_KEY);
    return isTheme(v) ? v : null;
  } catch {
    return null;
  }
}

function store(theme: ThemeName): void {
  try {
    window.localStorage.setItem(THEME_KEY, theme);
  } catch {
    // Storage blocked (private mode, policy): the choice lasts for this page only.
  }
}

function darkQuery(): MediaQueryList | null {
  return typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-color-scheme: dark)")
    : null;
}

let state: Ref<ThemeName> | null = null;
const listeners = new Set<Listener>();

function apply(theme: ThemeName): void {
  if (typeof document !== "undefined") document.documentElement.dataset.theme = theme;
}

function set(theme: ThemeName): void {
  if (!state || state.value === theme) return;
  state.value = theme;
  apply(theme);
  for (const cb of [...listeners]) cb(theme);
}

function init(): Ref<ThemeName> {
  const media = darkQuery();
  const initial = stored() ?? (media?.matches ? "night" : "light");
  const s = ref<ThemeName>(initial);
  apply(initial);
  // Follow the system until the user has chosen.
  media?.addEventListener?.("change", (e) => {
    if (stored() === null) set(e.matches ? "night" : "light");
  });
  return s;
}

export function useTheme() {
  state ??= init();
  return {
    theme: readonly(state) as Readonly<Ref<ThemeName>>,
    toggle(): void {
      const next: ThemeName = state!.value === "light" ? "night" : "light";
      store(next);
      set(next);
    },
    /**
     * The resolved token values, read from <html>, or from `el` when given so a subtree
     * scoped with its own data-theme (the lab gallery's sheets) gets its own colours.
     */
    tokens(el?: Element): Record<string, string> {
      // Read at the element that sets the theme: the tokens are declared there.
      const scope = el?.closest("[data-theme]") ?? document.documentElement;
      const style = getComputedStyle(scope);
      return Object.fromEntries(TOKEN_NAMES.map((n) => [n, style.getPropertyValue(n).trim()]));
    },
    /** The theme of `el`'s nearest data-theme ancestor, else the document theme. */
    themeAt(el?: Element): ThemeName {
      if (typeof document === "undefined") return "light";
      const scope = el?.closest("[data-theme]") ?? document.documentElement;
      return scope.getAttribute("data-theme") === "night" ? "night" : "light";
    },
    /** Calls cb after every theme change; returns the unsubscribe function. */
    onChange(cb: Listener): () => void {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
  };
}
