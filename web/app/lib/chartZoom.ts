// Zoom and pan on a time axis (Plan W2 Task 10a), pure. A view is { min, max } in axis
// units. With an extent (a chart that holds all its data) the view stays inside it and
// zooming out to it returns null, "the full extent"; without one (a fetched window the
// card asks the server about) it moves freely.

export type View = { min: number; max: number };

/** `factor` < 1 zooms in, > 1 out, around `anchor` (0..1 across the plot). */
export function zoomAt(view: View, anchor: number, factor: number, extent: View | null, minSpan = 0): View | null {
  const a = Math.min(1, Math.max(0, anchor));
  const span = view.max - view.min;
  let next = Math.max(span * factor, minSpan);
  const at = view.min + a * span;
  if (extent) {
    const full = extent.max - extent.min;
    if (next >= full) return null;
    next = Math.min(next, full);
    let min = at - a * next;
    min = Math.max(extent.min, Math.min(min, extent.max - next));
    return { min, max: min + next };
  }
  const min = at - a * next;
  return { min, max: min + next };
}

/** Shifts the view by `frac` of its width (positive: later). */
export function panBy(view: View, frac: number, extent: View | null): View {
  const span = view.max - view.min;
  let min = view.min + frac * span;
  if (extent) min = Math.max(extent.min, Math.min(min, extent.max - span));
  return { min, max: min + span };
}
