import { useEffect, useMemo, useRef, useState } from "react";
import { AtlasEngine, type AtlasManifest, type Mode } from "../lib/atlasEngine";

export type Arrangement = "scatter" | "grid" | "layers";

interface Props {
  manifest: AtlasManifest;
  base: string;
  layouts: Record<string, { image_ids: string[]; coords: number[][] }>;
  layoutKey: string; // e.g. "umap-2", "tsne-3"
  mode: Mode;
  arrangement: Arrangement;
  visibleIds: Set<string> | null;
  rankedIds: string[] | null; // search order for grid/stack
  selectedId: string | null;
  imageScale: number;
  onSelect: (id: string) => void;
  onDeselect?: () => void;
  thumbUrl: (id: string) => string;
  previewUrl: (id: string) => string;
}

/** Normalize layout coords into [-1,1] (keeping aspect), z=0 for 2D. */
function normalizeLayout(
  ids: string[],
  layout: { image_ids: string[]; coords: number[][] },
  dim: number,
): Float32Array {
  const index = new Map<string, number>();
  layout.image_ids.forEach((id, i) => index.set(id, i));
  const n = ids.length;
  const out = new Float32Array(n * 3);
  const mins = [Infinity, Infinity, Infinity], maxs = [-Infinity, -Infinity, -Infinity];
  for (const c of layout.coords) {
    for (let k = 0; k < dim; k++) {
      if (c[k] < mins[k]) mins[k] = c[k];
      if (c[k] > maxs[k]) maxs[k] = c[k];
    }
  }
  const range = Math.max(...[0, 1, 2].slice(0, dim).map((k) => maxs[k] - mins[k])) || 1;
  for (let i = 0; i < n; i++) {
    const j = index.get(ids[i]);
    if (j === undefined) continue;
    const c = layout.coords[j];
    for (let k = 0; k < 3; k++) {
      out[i * 3 + k] = k < dim ? ((c[k] - (mins[k] + maxs[k]) / 2) / range) * 2 : 0;
    }
    if (dim === 2) out[i * 3 + 1] *= -1; // screen y up
  }
  return out;
}

/** Visible images packed into a tight grid, ordered by rank or by layout proximity. */
function gridPositions(
  ids: string[], base: Float32Array, visible: Set<string> | null, ranked: string[] | null,
): Float32Array {
  const out = new Float32Array(base);
  let order: number[];
  const idx = new Map(ids.map((id, i) => [id, i]));
  if (ranked && ranked.length) {
    order = ranked.map((id) => idx.get(id)).filter((i): i is number => i !== undefined);
  } else {
    order = [];
    for (let i = 0; i < ids.length; i++) if (!visible || visible.has(ids[i])) order.push(i);
    // sort by layout position (row bands, then x) so similar images sit together
    const bands = Math.max(1, Math.round(Math.sqrt(order.length)));
    order.sort((a, b) => {
      const ra = Math.floor(((base[a * 3 + 1] + 1) / 2) * bands);
      const rb = Math.floor(((base[b * 3 + 1] + 1) / 2) * bands);
      return rb - ra || base[a * 3] - base[b * 3];
    });
  }
  const n = order.length;
  const cols = Math.max(1, Math.ceil(Math.sqrt(n * 1.6)));
  const rows = Math.ceil(n / cols);
  const cell = 0.026;
  order.forEach((g, k) => {
    const c = k % cols, r = Math.floor(k / cols);
    out[g * 3] = (c - (cols - 1) / 2) * cell;
    out[g * 3 + 1] = ((rows - 1) / 2 - r) * cell;
    out[g * 3 + 2] = 0;
  });
  return out;
}

/** Layered sheet: similar images grouped (2D layout), every image in its own
 *  (x, y) cell so nothing hides another face-on, and three depth layers
 *  taken from the 3D layout of the same method. */
export const LAYER_CELL = 0.03;
export const LAYER_DEPTH = LAYER_CELL * 1.6; // shallow: ~3 images deep in total, parallax without hiding
function layeredPositions(
  ids: string[], base2: Float32Array, base3: Float32Array | null, visible: Set<string> | null,
): Float32Array {
  const out = new Float32Array(ids.length * 3);
  const order: number[] = [];
  for (let i = 0; i < ids.length; i++) {
    if (!visible || visible.has(ids[i])) order.push(i);
    else { out[i * 3] = base2[i * 3] * 6; out[i * 3 + 1] = base2[i * 3 + 1] * 6; }
  }
  const n = order.length;
  if (!n) return out;
  // blend raw layout position with its rank so dense clusters open up but islands stay islands
  const blend = (axis: number) => {
    const v = order.map((g) => base2[g * 3 + axis]);
    const lo = Math.min(...v), hi = Math.max(...v), span = hi - lo || 1;
    const rk = new Float32Array(n);
    order.map((_, k) => k).sort((p, q) => v[p] - v[q]).forEach((k, r) => { rk[k] = n > 1 ? r / (n - 1) : 0.5; });
    return v.map((x, k) => 0.45 * ((x - lo) / span) + 0.55 * rk[k]);
  };
  const ux = blend(0), uy = blend(1);
  const slack = 1.3, aspect = 1.6;
  const cols = Math.max(1, Math.ceil(Math.sqrt(n * slack * aspect)));
  const rows = Math.max(1, Math.ceil((n * slack) / cols));
  const occ = new Uint8Array(cols * rows);
  // place points nearest their target first-come; process from the middle outward for balance
  const seq = order.map((_, k) => k).sort((p, q) =>
    Math.hypot(ux[p] - 0.5, uy[p] - 0.5) - Math.hypot(ux[q] - 0.5, uy[q] - 0.5));
  const cellOf = new Int32Array(n);
  for (const k of seq) {
    const tx = ux[k] * (cols - 1), ty = uy[k] * (rows - 1);
    const cx = Math.round(tx), cy = Math.round(ty);
    let found = -1;
    for (let r = 0; found < 0 && r < cols + rows; r++) {
      let best = Infinity;
      for (let dy = -r; dy <= r; dy++) {
        const y = cy + dy;
        if (y < 0 || y >= rows) continue;
        const step = Math.abs(dy) === r ? 1 : 2 * r || 1;   // ring perimeter only
        for (let dx = -r; dx <= r; dx += step) {
          const x = cx + dx;
          if (x < 0 || x >= cols || occ[y * cols + x]) continue;
          const d = (x - tx) ** 2 + (y - ty) ** 2;
          if (d < best) { best = d; found = y * cols + x; }
        }
      }
    }
    occ[found] = 1;
    cellOf[k] = found;
  }
  // depth: tertiles of the 3D layout's z → back / middle / front
  let layer = new Int8Array(n).fill(1);
  if (base3) {
    const z = order.map((g) => base3[g * 3 + 2]);
    const sorted = [...z].sort((p, q) => p - q);
    const t1 = sorted[Math.floor(n / 3)], t2 = sorted[Math.floor((2 * n) / 3)];
    layer = Int8Array.from(z.map((v) => (v < t1 ? 0 : v < t2 ? 1 : 2)));
  }
  const C = LAYER_CELL, depth = LAYER_DEPTH;
  order.forEach((g, k) => {
    const c = cellOf[k] % cols, r = Math.floor(cellOf[k] / cols);
    out[g * 3] = (c - (cols - 1) / 2) * C;
    out[g * 3 + 1] = ((rows - 1) / 2 - r) * C;
    out[g * 3 + 2] = (layer[k] - 1) * depth;
  });
  return out;
}

export function AtlasView(p: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const engineRef = useRef<AtlasEngine | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const ids = useMemo(() => {
    const src = p.layouts["umap-2"]?.image_ids ?? Object.keys(p.manifest.items);
    return [...new Set(src)];
  }, [p.layouts, p.manifest]);

  // create engine once
  useEffect(() => {
    if (!ref.current) return;
    const eng = new AtlasEngine({
      container: ref.current,
      manifest: p.manifest,
      ids,
      base: p.base,
      thumbUrl: p.thumbUrl,
      previewUrl: p.previewUrl,
      onSelect: (id) => onSelectRef.current(id),
      onBackground: () => onDeselectRef.current?.(),
      focusOnSelect: true,
      onHover: setHover,
    });
    engineRef.current = eng;
    return () => { eng.dispose(); engineRef.current = null; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.manifest]);

  const onSelectRef = useRef(p.onSelect);
  onSelectRef.current = p.onSelect;
  const onDeselectRef = useRef(p.onDeselect);
  onDeselectRef.current = p.onDeselect;

  useEffect(() => { engineRef.current?.setMode(p.mode); }, [p.mode]);

  // positions: layout × arrangement × filter
  const first = useRef(true);
  useEffect(() => {
    const eng = engineRef.current;
    const L = p.layouts[p.layoutKey];
    if (!eng || !L) return;
    const dim = p.layoutKey.endsWith("-3") ? 3 : 2;
    let pos = normalizeLayout(ids, L, dim);
    if (p.arrangement === "grid") pos = gridPositions(ids, pos, p.visibleIds, p.rankedIds);
    if (p.arrangement === "layers") {
      const L3 = p.layouts[p.layoutKey.replace(/-2$/, "-3")];
      pos = layeredPositions(ids, pos, L3 ? normalizeLayout(ids, L3, 3) : null, p.visibleIds);
    }
    eng.setScaleOverride(p.arrangement === "layers" ? LAYER_CELL * 0.78 : null);
    eng.setLayerDepth(p.arrangement === "layers" ? LAYER_DEPTH : 0);
    eng.setPositions(pos, !first.current);
    first.current = false;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.layoutKey, p.arrangement, p.layouts, p.rankedIds, p.arrangement !== "scatter" ? p.visibleIds : null]);

  useEffect(() => { engineRef.current?.setVisible(p.visibleIds); }, [p.visibleIds]);
  useEffect(() => {
    const eng = engineRef.current;
    if (!eng) return;
    // detail panel: 400px on the right (full-width on phones, handled in the engine)
    eng.setFocusInset(p.selectedId ? 400 : 0);
    eng.setSelected(p.selectedId);
  }, [p.selectedId]);
  useEffect(() => { engineRef.current?.setImageScale(p.imageScale); }, [p.imageScale]);

  return (
    <div className="atlas-view">
      <div ref={ref} className="atlas-canvas" />
      {hover && <div className="atlas-hover-id">{hover}</div>}
      <button className="atlas-fit" onClick={() => engineRef.current?.fit(600)} title="Fit to view (F)">
        ⤢ Fit
      </button>
    </div>
  );
}
