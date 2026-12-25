// Request widths for /charts. The server downsamples to about one point per pixel of
// `width` and clamps it; these mirror src/analyst/charts/payload.py (MIN_WIDTH,
// MAX_WIDTH, DEFAULT_WIDTH) so the client never asks for a width the server rewrites.
export const MIN_WIDTH = 100;
export const MAX_WIDTH = 4000;
export const DEFAULT_WIDTH = 1200;
/** Widths are rounded up to 40px buckets so small resizes reuse the cached payload. */
export const WIDTH_BUCKET = 40;

/** CSS px to the request width: rounded up to a 40px bucket, clamped to MIN..MAX. Unmeasured (0) is the default. */
export function widthBucket(px: number): number {
  if (!Number.isFinite(px) || px <= 0) return DEFAULT_WIDTH;
  const up = Math.ceil(px / WIDTH_BUCKET) * WIDTH_BUCKET;
  return Math.max(MIN_WIDTH, Math.min(MAX_WIDTH, up));
}
