// Map geometry (Plan W2 Task 6). One in-memory FeatureCollection per (dataset, name)
// for the session. Rings are left as they arrive: this project's GeoJSON is clockwise
// in the d3-geo sense, and reversing a ring fills the whole viewport.

import { geoMercator, geoPath, type GeoPermissibleObjects } from "d3-geo";
import { api } from "./api";
import { sequential, type Theme } from "./palette";

export type GeoGeometry =
  | { type: "Polygon"; coordinates: number[][][] }
  | { type: "MultiPolygon"; coordinates: number[][][][] }
  | { type: string; coordinates?: unknown };

export type GeoFeature = {
  type: "Feature";
  properties: Record<string, unknown> | null;
  geometry: GeoGeometry | null;
};

export type GeoCollection = {
  type: "FeatureCollection";
  features: GeoFeature[];
};

export type MapJoinData = {
  key_property: string;
  keys: (string | null)[];
  values: (number | null)[];
};

export type JoinedFeature = {
  feature: GeoFeature;
  key: string | null;
  /** Null when the feature's key is absent from the payload or the value is null. A gap, not 0. */
  value: number | null;
};

const cache = new Map<string, Promise<GeoCollection>>();

const cacheKey = (dataset: string, name: string) => `${dataset}\0${name}`;

export function clearGeometryCache(): void {
  cache.clear();
}

function asCollection(json: unknown): GeoCollection {
  if (typeof json !== "object" || json === null) throw new Error("geometry is not a FeatureCollection");
  const o = json as { type?: unknown; features?: unknown };
  if (o.type !== "FeatureCollection" || !Array.isArray(o.features)) {
    throw new Error("geometry is not a FeatureCollection");
  }
  return { type: "FeatureCollection", features: o.features as GeoFeature[] };
}

/** Lab pages and tests supply geometry when no server is serving /geo. */
export function rememberGeometry(dataset: string, name: string, json: unknown): void {
  cache.set(cacheKey(dataset, name), Promise.resolve(asCollection(json)));
}

/** Fetches once per (dataset, name). A failed fetch is not cached. */
export function loadGeometry(baseUrl: string, dataset: string, name: string): Promise<GeoCollection> {
  const key = cacheKey(dataset, name);
  const hit = cache.get(key);
  if (hit) return hit;
  const pending = api(baseUrl).geo(dataset, name).then(asCollection);
  cache.set(key, pending);
  pending.catch(() => {
    if (cache.get(key) === pending) cache.delete(key);
  });
  return pending;
}

/** Each feature's `properties[key_property]` joined to the payload value. Missing keys stay null. */
export function joinMap(features: GeoFeature[], payload: MapJoinData): JoinedFeature[] {
  const byKey = new Map<string, number | null>();
  payload.keys.forEach((k, i) => {
    if (k == null) return;
    const v = payload.values[i];
    byKey.set(String(k), typeof v === "number" && Number.isFinite(v) ? v : null);
  });
  return features.map((feature) => {
    const raw = feature.properties?.[payload.key_property];
    const key = raw == null || raw === "" ? null : String(raw);
    const value = key != null && byKey.has(key) ? (byKey.get(key) ?? null) : null;
    return { feature, key, value };
  });
}

/** "not on the map: A, B", or null when every key matched a feature. */
export function unmatchedLine(unmatched: string[]): string | null {
  if (!unmatched.length) return null;
  return `not on the map: ${unmatched.join(", ")}`;
}

/** A feature with no value is the rule colour and carries no sequential tint. */
export function featureColor(
  value: number | null,
  theme: Theme,
  tok: Record<string, string>,
  t: number,
): { fill: string; tint: boolean } {
  if (value === null || !Number.isFinite(value)) return { fill: tok["--rule"] || "transparent", tint: false };
  return { fill: sequential(Math.min(1, Math.max(0, t)), theme), tint: true };
}

/**
 * Projected planar area of one feature, in square pixels, with the projection fitted
 * to it. The ring is not rewritten: a clockwise ring stays the small polygon.
 */
export function projectedArea(feature: GeoFeature, width: number, height: number): number {
  const proj = geoMercator().fitSize([width, height], feature as unknown as GeoPermissibleObjects);
  return geoPath(proj).area(feature as unknown as GeoPermissibleObjects);
}
