import { useCallback, useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { AtlasEngine, type AtlasManifest } from "../lib/atlasEngine";
import type { TimelineIndex } from "../lib/api";
import { Histogram, fmtDate, fmtTime, type Granularity } from "./TimelineView";

export type TimelineShape = "ribbon" | "spiral";

interface Props {
  manifest: AtlasManifest;
  base: string;
  engineIds: string[];               // every published image (stable order)
  ids: string[];                     // search ∩ tags
  timeline: TimelineIndex;
  range: [number, number] | null;
  onRange: (r: [number, number] | null) => void;
  granularity: Granularity;
  shape: TimelineShape;
  selectedId: string | null;
  onSelect: (id: string) => void;
  onDeselect?: () => void;
  thumbUrl: (id: string) => string;
  previewUrl: (id: string) => string;
}

const C = 0.05;          // grid cell (world units)
const IMG = 0.047;       // image size
const ROWS = 6;          // wall height in images (ribbon)
const SROWS = 4;         // spiral band height
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const ut = (s: number) => new Date(s * 1000);

function gKey(t: number, g: Granularity) {
  const d = ut(t);
  return g === "year" ? `${d.getUTCFullYear()}` :
    g === "month" ? `${d.getUTCFullYear()}-${d.getUTCMonth()}` :
    `${d.getUTCFullYear()}-${d.getUTCMonth()}-${d.getUTCDate()}`;
}
function gLabel(t: number, g: Granularity) {
  const d = ut(t);
  return g === "year" ? `${d.getUTCFullYear()}` :
    g === "month" ? `${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}` :
    `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}`;
}

interface Group { key: string; label: string; t0: number; t1: number; n: number; exact: number; center: THREE.Vector3; labelPos: THREE.Vector3 }
interface Layout { pos: Float32Array; groups: Group[]; items: { g: number; t: number; x: number; y: number; z: number }[]; visible: Set<string>; extent: number }

/* ─── geometry ─────────────────────────────────────────────────── */

const ribbonPoint = (s: number, y: number) => new THREE.Vector3(s, y, 0.9 * Math.sin(s / 7));

function spiralPoint(a: number, row: number) {
  const R = 5.5, pitch = SROWS * C + 0.75;
  const ang = a / R;
  const y = (ang / (Math.PI * 2)) * pitch + row * C;
  return new THREE.Vector3(R * Math.cos(ang), y, R * Math.sin(ang));
}

function computeLayout(
  engineIds: string[], ids: string[], timeline: TimelineIndex,
  range: [number, number] | null, gran: Granularity, shape: TimelineShape, prev: Float32Array | null,
): Layout {
  const index = new Map(engineIds.map((id, i) => [id, i]));
  const pos = prev ? new Float32Array(prev) : new Float32Array(engineIds.length * 3);
  const list: { id: string; g: number; t: number }[] = [];
  for (const id of ids) {
    const e = timeline[id];
    const g = index.get(id);
    if (!e || g === undefined) continue;
    if (range && (e[0] < range[0] || e[0] > range[1])) continue;
    list.push({ id, g, t: e[0] });
  }
  list.sort((a, b) => a.t - b.t || (a.id < b.id ? -1 : 1));

  const groups: Group[] = [];
  const items: Layout["items"] = [];
  const rows = shape === "ribbon" ? ROWS : SROWS;
  let s = 0;
  let i = 0;
  let lastT1 = list.length ? list[0].t : 0;
  while (i < list.length) {
    const key = gKey(list[i].t, gran);
    let j = i;
    while (j < list.length && gKey(list[j].t, gran) === key) j++;
    const n = j - i;
    // compressed gap: proportional to log of real elapsed days
    if (groups.length) {
      const days = Math.max(0, (list[i].t - lastT1) / 86400);
      s += C * 1.4 + C * 2.4 * Math.log2(1 + days);
    }
    const cols = Math.ceil(n / rows);
    let exact = 0;
    for (let k = 0; k < n; k++) {
      const it = list[i + k];
      if (timeline[it.id][1] !== "d") exact++;
      const col = Math.floor(k / rows), row = k % rows;
      const p = shape === "ribbon"
        ? ribbonPoint(s + col * C, row * C + C * 0.5)
        : spiralPoint(s + col * C, row);
      pos[it.g * 3] = p.x; pos[it.g * 3 + 1] = p.y; pos[it.g * 3 + 2] = p.z;
      items.push({ g: it.g, t: it.t, x: p.x, y: p.y, z: p.z });
    }
    const mid = s + ((cols - 1) * C) / 2;
    const center = shape === "ribbon" ? ribbonPoint(mid, (Math.min(rows, n) * C) / 2) : spiralPoint(mid, Math.min(rows, n) / 2 - 0.5);
    const labelPos = shape === "ribbon"
      ? ribbonPoint(mid, -0.06)
      : (() => { const p = spiralPoint(mid, -1.1); return p.setX(p.x * 1.0).setZ(p.z * 1.0); })();
    groups.push({ key, label: gLabel(list[i].t, gran), t0: list[i].t, t1: list[j - 1].t, n, exact, center, labelPos });
    s += cols * C;
    lastT1 = list[j - 1].t;
    i = j;
  }
  return { pos, groups, items, visible: new Set(list.map((l) => l.id)), extent: s };
}

/* ─── labels & axis ────────────────────────────────────────────── */

function textSprite(text: string, h: number, color: string, weight = 500) {
  const px = 64;
  const c = document.createElement("canvas");
  const g = c.getContext("2d")!;
  const font = `${weight} ${px}px -apple-system, "SF Pro Display", Inter, system-ui, sans-serif`;
  g.font = font;
  const w = Math.ceil(g.measureText(text).width) + 16;
  c.width = w; c.height = px + 16;
  g.font = font; g.fillStyle = color; g.textBaseline = "middle";
  g.fillText(text, 8, c.height / 2);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.NoColorSpace;
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false });
  const sp = new THREE.Sprite(mat);
  sp.scale.set((h * c.width) / c.height, h, 1);
  return sp;
}

function buildOverlay(L: Layout, shape: TimelineShape, gran: Granularity): THREE.Object3D {
  const root = new THREE.Group();
  if (!L.groups.length) return root;
  // axis line
  const pts: THREE.Vector3[] = [];
  if (shape === "ribbon") {
    for (let s = -0.3; s <= L.extent + 0.3; s += 0.08) pts.push(ribbonPoint(s, -0.015));
  } else {
    for (let a = -0.2; a <= L.extent + 0.2; a += 0.05) pts.push(spiralPoint(a, -0.6));
  }
  root.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x3a3a3a })));

  // year markers + group labels (skip labels that would collide)
  let lastYear = -1;
  let lastLabelS = -Infinity;
  const tickMat = new THREE.LineBasicMaterial({ color: 0x555555 });
  L.groups.forEach((g, gi) => {
    const y = ut(g.t0).getUTCFullYear();
    if (y !== lastYear) {
      lastYear = y;
      const top = g.center.clone();
      if (shape === "ribbon") {
        const base = ribbonPoint(g.center.x - 0.03 - ((Math.ceil(g.n / ROWS) - 1) * C) / 2, 0);
        const line = new THREE.BufferGeometry().setFromPoints([base.clone().setY(-0.12), base.clone().setY(ROWS * C + 0.12)]);
        root.add(new THREE.Line(line, tickMat));
        const yl = textSprite(String(y), 0.11, "#e8e8e8", 600);
        yl.position.copy(base).setY(ROWS * C + 0.2);
        yl.center.set(0, 0.5);
        root.add(yl);
      } else {
        const yl = textSprite(String(y), 0.16, "#e8e8e8", 600);
        const out = top.clone().setY(0).normalize().multiplyScalar(0.35);
        yl.position.copy(top).add(out).setY(top.y + SROWS * C);
        root.add(yl);
      }
    }
    const isMonthStart = gi === 0 || ut(L.groups[gi - 1].t0).getUTCMonth() !== ut(g.t0).getUTCMonth();
    const along = shape === "ribbon" ? g.center.x : gi;
    const minGap = shape === "ribbon" ? 0.22 : 2;
    if (gran !== "day" || isMonthStart || along - lastLabelS > minGap) {
      const text = gran === "day" && isMonthStart ? `${MONTHS[ut(g.t0).getUTCMonth()]} ${ut(g.t0).getUTCDate()}` : g.label;
      const lab = textSprite(text, gran === "day" && !isMonthStart ? 0.028 : 0.04, isMonthStart ? "#bdbdbd" : "#7a7a7a");
      lab.position.copy(g.labelPos);
      root.add(lab);
      lastLabelS = along;
    }
  });
  return root;
}

/* ─── component ────────────────────────────────────────────────── */

export function Timeline3D(p: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const engineRef = useRef<AtlasEngine | null>(null);
  const layoutRef = useRef<Layout | null>(null);
  const prevPos = useRef<Float32Array | null>(null);
  const [hover, setHover] = useState<{ id: string; x: number; y: number } | null>(null);
  const mouse = useRef({ x: 0, y: 0 });
  const [cur, setCur] = useState<number>(-1);      // current group index
  const [playing, setPlaying] = useState(false);
  const [layoutVer, setLayoutVer] = useState(0);
  const onSelectRef = useRef(p.onSelect);
  onSelectRef.current = p.onSelect;
  const onDeselectRef = useRef(p.onDeselect);
  onDeselectRef.current = p.onDeselect;

  // engine
  useEffect(() => {
    if (!ref.current) return;
    const eng = new AtlasEngine({
      container: ref.current,
      manifest: p.manifest,
      ids: p.engineIds,
      base: p.base,
      thumbUrl: p.thumbUrl,
      previewUrl: p.previewUrl,
      onSelect: (id) => onSelectRef.current(id),
      onHover: (id) => setHover(id ? { id, x: mouse.current.x, y: mouse.current.y } : null),
      keyboardPan: false,
      onBackground: () => onDeselectRef.current?.(),
    });
    eng.setMode("3d");
    eng.setAutoFit(false);
    eng.setScaleOverride(IMG);
    eng.setMaxDistance(400);
    engineRef.current = eng;
    return () => { eng.dispose(); engineRef.current = null; layoutRef.current = null; prevPos.current = null; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.manifest, p.engineIds]);

  // camera helpers
  const viewOffset = useCallback((shape: TimelineShape) =>
    shape === "ribbon" ? new THREE.Vector3(0.62, 0.1, 0.42) : new THREE.Vector3(0, 0.6, 1.8), []);

  const flyToGroup = useCallback((gi: number, dur = 900) => {
    const eng = engineRef.current, L = layoutRef.current;
    if (!eng || !L || !L.groups[gi]) return;
    const target = L.groups[gi].center.clone();
    let off = eng.getCameraOffset();
    if (p.shape === "spiral") {
      // look at the band from outside the cylinder, slightly ahead in time
      const out = target.clone().setY(0).normalize().applyAxisAngle(new THREE.Vector3(0, 1, 0), 0.35);
      off = out.multiplyScalar(0.95).add(new THREE.Vector3(0, 0.42, 0));
    } else if (off.length() > 2 || off.length() < 0.15) {
      off = viewOffset("ribbon");
    }
    eng.setFog(p.shape === "spiral" ? 2.4 : 1.6, p.shape === "spiral" ? 9 : 12);
    eng.flyTo(target, target.clone().add(off), dur);
    setCur(gi);
  }, [p.shape, viewOffset]);

  const overview = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.setFog(null);
    eng.fit(900);
  }, []);

  const nearestGroupToTime = useCallback((t: number) => {
    const L = layoutRef.current;
    if (!L || !L.groups.length) return -1;
    let best = 0, bd = Infinity;
    L.groups.forEach((g, i) => {
      const d = t < g.t0 ? g.t0 - t : t > g.t1 ? t - g.t1 : 0;
      if (d < bd) { bd = d; best = i; }
    });
    return best;
  }, []);

  // layout (filters, range, granularity, shape)
  const lastShape = useRef<TimelineShape | null>(null);
  useEffect(() => {
    const eng = engineRef.current;
    if (!eng) return;
    const L = computeLayout(p.engineIds, p.ids, p.timeline, p.range, p.granularity, p.shape, prevPos.current);
    const first = !prevPos.current;
    const keepT = layoutRef.current && cur >= 0 ? layoutRef.current.groups[cur]?.t0 : null;
    layoutRef.current = L;
    prevPos.current = L.pos;
    eng.setPositions(L.pos, !first);
    eng.setVisible(L.visible);
    eng.setOverlay(buildOverlay(L, p.shape, p.granularity));
    setLayoutVer((v) => v + 1);
    if (!L.groups.length) return;

    eng.setFog(p.shape === "spiral" ? 2.4 : 1.6, p.shape === "spiral" ? 9 : 12);
    if (first || lastShape.current !== p.shape) {
      // opening view: the most recent work, seen at an angle down the wall
      const gi = L.groups.length - 1;
      const target = L.groups[gi].center.clone();
      const off = p.shape === "spiral"
        ? target.clone().setY(0).normalize().applyAxisAngle(new THREE.Vector3(0, 1, 0), 0.35).multiplyScalar(0.95).add(new THREE.Vector3(0, 0.42, 0))
        : viewOffset("ribbon");
      eng.flyTo(target, target.clone().add(off), first ? 0 : 1200);
      setCur(gi);
    } else {
      const gi = keepT != null ? nearestGroupToTime(keepT) : L.groups.length - 1;
      flyToGroup(gi, 1100);
    }
    lastShape.current = p.shape;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.ids, p.timeline, p.range, p.granularity, p.shape, p.engineIds]);

  useEffect(() => { engineRef.current?.setSelected(p.selectedId); }, [p.selectedId]);

  // track which group the camera is looking at
  useEffect(() => {
    const iv = setInterval(() => {
      const eng = engineRef.current, L = layoutRef.current;
      if (!eng || !L || !L.items.length || eng.isFlying()) return;
      const t = eng.getTarget();
      let best = -1, bd = Infinity;
      for (let k = 0; k < L.items.length; k += 2) {
        const it = L.items[k];
        const d = (it.x - t.x) ** 2 + (it.y - t.y) ** 2 + (it.z - t.z) ** 2;
        if (d < bd) { bd = d; best = k; }
      }
      if (best >= 0) {
        const gi = nearestGroupToTime(L.items[best].t);
        setCur((c) => (c === gi ? c : gi));
      }
    }, 250);
    return () => clearInterval(iv);
  }, [nearestGroupToTime, layoutVer]);

  // play: step through time
  useEffect(() => {
    if (!playing) return;
    const iv = setInterval(() => {
      const L = layoutRef.current;
      if (!L) return;
      setCur((c) => {
        const next = c + 1;
        if (next >= L.groups.length) { setPlaying(false); return c; }
        flyToGroup(next, 1100);
        return next;
      });
    }, 1400);
    return () => clearInterval(iv);
  }, [playing, flyToGroup]);

  // keyboard: ← → step, space play, o overview
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return;
      const L = layoutRef.current;
      if (!L) return;
      if (e.key === "ArrowRight") { e.preventDefault(); setPlaying(false); flyToGroup(Math.min(L.groups.length - 1, cur + 1)); }
      if (e.key === "ArrowLeft") { e.preventDefault(); setPlaying(false); flyToGroup(Math.max(0, cur - 1)); }
      if (e.key === " ") { e.preventDefault(); setPlaying((v) => !v); }
      if (e.key === "o") overview();
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [cur, flyToGroup]);

  // fly to an image when it's selected from the timeline
  const lastSel = useRef<string | null>(null);
  const homeView = useRef<{ t: THREE.Vector3; p: THREE.Vector3 } | null>(null);
  useEffect(() => {
    const id = p.selectedId, eng = engineRef.current, L = layoutRef.current;
    if (!eng || !L) return;
    if (!id) {                                   // closed → back to the view before focusing
      if (lastSel.current && homeView.current) {
        const h = homeView.current;
        eng.flyTo(h.t, h.p, 900);
      }
      lastSel.current = null;
      homeView.current = null;
      return;
    }
    if (id === lastSel.current) return;
    if (!lastSel.current) {
      const t = eng.getTarget();
      homeView.current = { t, p: t.clone().add(eng.getCameraOffset()) };
    }
    lastSel.current = id;
    const gi = p.engineIds.indexOf(id);
    const it = L.items.find((x) => x.g === gi);
    if (!it) return;
    const target = new THREE.Vector3(it.x, it.y, it.z);
    const off = eng.getCameraOffset().normalize().multiplyScalar(0.22);   // close: image fills the view
    eng.flyTo(target, target.clone().add(off), 900);
  }, [p.selectedId, p.engineIds]);

  const L = layoutRef.current;
  const g = L && cur >= 0 ? L.groups[cur] : null;
  const shown = L?.visible.size ?? 0;
  const hoverT = hover ? p.timeline[hover.id] : null;

  return (
    <div className="t3d" onPointerMove={(e) => { mouse.current = { x: e.clientX, y: e.clientY }; }}>
      <div ref={ref} className="t3d-canvas" />

      <div className="t3d-now" aria-live="polite">
        {g ? (
          <>
            <div className="t3d-now-date">
              {p.granularity === "day"
                ? `${DAYS[ut(g.t0).getUTCDay()]} ${MONTHS[ut(g.t0).getUTCMonth()]} ${ut(g.t0).getUTCDate()}, ${ut(g.t0).getUTCFullYear()}`
                : g.label}
            </div>
            <div className="t3d-now-meta">
              {g.n.toLocaleString()} image{g.n === 1 ? "" : "s"}
              {p.granularity === "day" && g.exact > 0 ? ` · ${fmtTime(g.t0)}–${fmtTime(g.t1)}` : ""}
              {g.exact < g.n && <span className="tl-approx"> · {g.exact === 0 ? "file dates" : `${Math.round((g.exact / g.n) * 100)}% exact`}</span>}
              <span className="t3d-pos"> · {cur + 1} / {L!.groups.length}</span>
            </div>
          </>
        ) : <div className="t3d-now-meta">No images in this range</div>}
      </div>

      {hover && hoverT && (
        <div className="t3d-tip" style={{ left: hover.x + 14, top: hover.y + 14 }}>
          {fmtDate(hoverT[0])} · {fmtTime(hoverT[0])}{hoverT[1] === "d" ? " (file date)" : ""}
        </div>
      )}

      <div className="t3d-bottom">
        <div className="t3d-controls">
          <button onClick={() => { setPlaying(false); flyToGroup(0); }} title="First">⏮</button>
          <button onClick={() => { setPlaying(false); flyToGroup(Math.max(0, cur - 1)); }} title="Previous (←)">◀</button>
          <button className="t3d-play" onClick={() => setPlaying((v) => !v)} title="Play through time (space)">
            {playing ? "❚❚ Pause" : "▶ Play"}
          </button>
          <button onClick={() => { setPlaying(false); flyToGroup(Math.min((L?.groups.length ?? 1) - 1, cur + 1)); }} title="Next (→)">▶</button>
          <button onClick={() => { setPlaying(false); flyToGroup((L?.groups.length ?? 1) - 1); }} title="Latest">⏭</button>
          <button onClick={overview} title="Overview (o)">Overview</button>
          <span className="t3d-count">{shown.toLocaleString()} images</span>
          <span className="t3d-help">drag to orbit · right-drag to pan · scroll to fly · click an image</span>
        </div>
        <Histogram
          allIds={p.engineIds}
          ids={p.ids}
          timeline={p.timeline}
          range={p.range}
          onRange={p.onRange}
          onJump={(t: number) => { setPlaying(false); flyToGroup(nearestGroupToTime(t)); }}
          cursor={g ? [g.t0, g.t1] : null}
        />
      </div>
    </div>
  );
}
