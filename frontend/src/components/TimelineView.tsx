import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { AtlasManifest } from "../lib/atlasEngine";
import type { TimelineIndex } from "../lib/api";

export type Granularity = "day" | "month" | "year";

interface Props {
  ids: string[];                      // filtered (search ∩ tags), any order
  allIds: string[];                   // unfiltered, for the histogram background
  timeline: TimelineIndex;
  manifest: AtlasManifest;
  range: [number, number] | null;     // unix seconds (wall clock as UTC)
  onRange: (r: [number, number] | null) => void;
  granularity: Granularity;
  newestFirst: boolean;
  rowHeight: number;
  selectedId: string | null;
  onSelect: (id: string) => void;
  thumbUrl: (id: string) => string;
  previewUrl: (id: string) => string;
}

const GAP = 5, HEAD = 46, GROUP_GAP = 22, OVERSCAN = 900;
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

const d = (s: number) => new Date(s * 1000); // read with getUTC* (values are wall-clock)
const pad2 = (n: number) => String(n).padStart(2, "0");
export const fmtTime = (s: number) => `${pad2(d(s).getUTCHours())}:${pad2(d(s).getUTCMinutes())}`;
export const fmtDate = (s: number) => {
  const x = d(s);
  return `${MONTHS[x.getUTCMonth()]} ${x.getUTCDate()}, ${x.getUTCFullYear()}`;
};
function groupKey(s: number, g: Granularity) {
  const x = d(s);
  if (g === "year") return `${x.getUTCFullYear()}`;
  if (g === "month") return `${x.getUTCFullYear()}-${pad2(x.getUTCMonth() + 1)}`;
  return `${x.getUTCFullYear()}-${pad2(x.getUTCMonth() + 1)}-${pad2(x.getUTCDate())}`;
}
function groupLabel(s: number, g: Granularity) {
  const x = d(s);
  if (g === "year") return `${x.getUTCFullYear()}`;
  if (g === "month") return `${MONTHS[x.getUTCMonth()]} ${x.getUTCFullYear()}`;
  return `${DAYS[x.getUTCDay()]} ${MONTHS[x.getUTCMonth()]} ${x.getUTCDate()}, ${x.getUTCFullYear()}`;
}

interface Tile { id: string; x: number; w: number }
type Block =
  | { kind: "head"; top: number; h: number; g: number }
  | { kind: "row"; top: number; h: number; tiles: Tile[] };
interface Group { key: string; label: string; t0: number; t1: number; n: number; exact: number; top: number }

export function TimelineView(p: Props) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [viewH, setViewH] = useState(800);
  const [scrollTop, setScrollTop] = useState(0);

  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      const cs = getComputedStyle(el);
      setWidth(el.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight));
      setViewH(el.clientHeight);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // chronological, filtered by range
  const sorted = useMemo(() => {
    const out: { id: string; t: number; src: string }[] = [];
    for (const id of p.ids) {
      const e = p.timeline[id];
      if (!e) continue;
      if (p.range && (e[0] < p.range[0] || e[0] > p.range[1])) continue;
      out.push({ id, t: e[0], src: e[1] });
    }
    out.sort((a, b) => (p.newestFirst ? b.t - a.t : a.t - b.t) || (a.id < b.id ? -1 : 1));
    return out;
  }, [p.ids, p.timeline, p.range, p.newestFirst]);

  // layout: group headers + justified rows
  const { blocks, groups, total } = useMemo(() => {
    const blocks: Block[] = [];
    const groups: Group[] = [];
    if (width <= 0) return { blocks, groups, total: 0 };
    let top = 0;
    let i = 0;
    while (i < sorted.length) {
      const key = groupKey(sorted[i].t, p.granularity);
      let j = i;
      while (j < sorted.length && groupKey(sorted[j].t, p.granularity) === key) j++;
      const items = sorted.slice(i, j);
      const ts = items.map((x) => x.t);
      const g: Group = {
        key, label: groupLabel(items[0].t, p.granularity),
        t0: Math.min(...ts), t1: Math.max(...ts), n: items.length,
        exact: items.filter((x) => x.src !== "d").length, top,
      };
      groups.push(g);
      blocks.push({ kind: "head", top, h: HEAD, g: groups.length - 1 });
      top += HEAD;
      // justified rows
      let cur: { id: string; ar: number }[] = [], sumAr = 0;
      const flush = (last: boolean) => {
        if (!cur.length) return;
        let h = (width - GAP * (cur.length - 1)) / sumAr;
        if (last && h > p.rowHeight * 1.25) h = p.rowHeight;
        let x = 0;
        const tiles = cur.map((c) => { const w = c.ar * h; const t = { id: c.id, x, w }; x += w + GAP; return t; });
        blocks.push({ kind: "row", top, h, tiles });
        top += h + GAP;
        cur = []; sumAr = 0;
      };
      for (const it of items) {
        const m = p.manifest.items[it.id];
        const ar = m ? Math.min(3, Math.max(0.33, m[3] / m[4])) : 1;
        cur.push({ id: it.id, ar }); sumAr += ar;
        if (sumAr * p.rowHeight + GAP * (cur.length - 1) >= width) flush(false);
      }
      flush(true);
      top += GROUP_GAP;
      i = j;
    }
    return { blocks, groups, total: top };
  }, [sorted, width, p.rowHeight, p.granularity, p.manifest]);

  useEffect(() => { scrollRef.current?.scrollTo({ top: 0 }); setScrollTop(0); }, [p.ids, p.range, p.granularity, p.newestFirst]);

  const visible = useMemo(() => {
    const lo = scrollTop - OVERSCAN, hi = scrollTop + viewH + OVERSCAN;
    let a = 0, b = blocks.length;
    while (a < b) { const m = (a + b) >> 1; if (blocks[m].top + blocks[m].h < lo) a = m + 1; else b = m; }
    const out: Block[] = [];
    for (let k = a; k < blocks.length && blocks[k].top < hi; k++) out.push(blocks[k]);
    return out;
  }, [blocks, scrollTop, viewH]);

  // current group (for sticky header + histogram cursor)
  const curGroup = useMemo(() => {
    let a = 0, b = groups.length - 1, ans = 0;
    while (a <= b) { const m = (a + b) >> 1; if (groups[m].top <= scrollTop + 1) { ans = m; a = m + 1; } else b = m - 1; }
    return groups[ans];
  }, [groups, scrollTop]);

  const raf = useRef(0);
  const onScroll = () => {
    cancelAnimationFrame(raf.current);
    raf.current = requestAnimationFrame(() => setScrollTop(scrollRef.current?.scrollTop ?? 0));
  };

  const jumpTo = (t: number) => {
    if (!groups.length) return;
    // nearest group in time
    let best = groups[0], bd = Infinity;
    for (const g of groups) {
      const dd = t < g.t0 ? g.t0 - t : t > g.t1 ? t - g.t1 : 0;
      if (dd < bd) { bd = dd; best = g; }
    }
    scrollRef.current?.scrollTo({ top: best.top, behavior: "smooth" });
  };

  const hiDpi = p.rowHeight * (window.devicePixelRatio || 1) > 210;
  const head = (g: Group, sticky = false) => (
    <div className={`tl-head${sticky ? " sticky" : ""}`}>
      <span className="tl-date">{g.label}</span>
      <span className="tl-meta">
        {p.granularity === "day" && g.exact > 0 ? `${fmtTime(g.t0)}–${fmtTime(g.t1)} · ` : ""}
        {g.n.toLocaleString()} image{g.n === 1 ? "" : "s"}
        {g.exact < g.n ? <span className="tl-approx" title="Some dates come from the file's creation date rather than the generator's timestamp"> · {g.exact === 0 ? "file dates" : `${Math.round((g.exact / g.n) * 100)}% exact`}</span> : null}
      </span>
    </div>
  );

  return (
    <div className="tl-wrap">
      <Histogram
        allIds={p.allIds} ids={p.ids} timeline={p.timeline}
        range={p.range} onRange={p.onRange} onJump={jumpTo}
        cursor={curGroup ? [curGroup.t0, curGroup.t1] : null}
      />
      <div className="tl-scroll" ref={scrollRef} onScroll={onScroll}>
        {curGroup && scrollTop > curGroup.top + 2 && head(curGroup, true)}
        <div className="tl-canvas" style={{ height: total }}>
          {visible.map((b) =>
            b.kind === "head" ? (
              <div key={"h" + b.top} style={{ position: "absolute", top: b.top, left: 0, right: 0, height: b.h }}>
                {head(groups[b.g])}
              </div>
            ) : (
              b.tiles.map((t) => {
                const e = p.timeline[t.id];
                return (
                  <button
                    key={t.id}
                    className={`g-tile${p.selectedId === t.id ? " selected" : ""}`}
                    style={{ top: b.top, left: t.x, width: t.w, height: b.h, backgroundImage: `url(${p.thumbUrl(t.id)})` }}
                    onClick={() => p.onSelect(t.id)}
                    aria-label={`Image made ${e ? fmtDate(e[0]) + " " + fmtTime(e[0]) : ""}`}
                    title={e ? `${fmtDate(e[0])} ${fmtTime(e[0])}${e[1] === "d" ? " (file date)" : ""}` : undefined}
                  >
                    {hiDpi && <img src={p.previewUrl(t.id)} alt="" loading="lazy" decoding="async" />}
                    {e && b.h > 120 && <span className="tl-stamp">{fmtTime(e[0])}</span>}
                  </button>
                );
              })
            ),
          )}
        </div>
        {!sorted.length && <div className="gallery-empty">No images in this time range.</div>}
      </div>
    </div>
  );
}

/* ─── Histogram scrubber ─────────────────────────────────────────── */

export function Histogram({ allIds, ids, timeline, range, onRange, onJump, cursor }: {
  allIds: string[]; ids: string[]; timeline: TimelineIndex;
  range: [number, number] | null; onRange: (r: [number, number] | null) => void;
  onJump: (t: number) => void; cursor: [number, number] | null;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [w, setW] = useState(0);
  const [drag, setDrag] = useState<[number, number] | null>(null);
  const [hoverX, setHoverX] = useState<number | null>(null);
  const H = 64, AXIS = 16;

  const [tMin, tMax] = useMemo(() => {
    let a = Infinity, b = -Infinity;
    for (const id of allIds) { const e = timeline[id]; if (e) { if (e[0] < a) a = e[0]; if (e[0] > b) b = e[0]; } }
    const DAY = 86400;
    return [Math.floor(a / DAY) * DAY, Math.ceil((b + 1) / DAY) * DAY];
  }, [allIds, timeline]);

  const nb = Math.max(20, Math.floor(w / 3));
  const bins = useMemo(() => {
    const all = new Float32Array(nb), sel = new Float32Array(nb);
    const span = tMax - tMin || 1;
    const idset = new Set(ids);
    for (const id of allIds) {
      const e = timeline[id]; if (!e) continue;
      const k = Math.min(nb - 1, Math.floor(((e[0] - tMin) / span) * nb));
      all[k]++; if (idset.has(id)) sel[k]++;
    }
    return { all, sel };
  }, [allIds, ids, timeline, tMin, tMax, nb]);

  useLayoutEffect(() => {
    const c = ref.current; if (!c) return;
    const ro = new ResizeObserver(() => setW(c.clientWidth));
    ro.observe(c); return () => ro.disconnect();
  }, []);

  const xToT = (x: number) => tMin + (Math.max(0, Math.min(w, x)) / w) * (tMax - tMin);
  const tToX = (t: number) => ((t - tMin) / (tMax - tMin)) * w;

  useEffect(() => {
    const c = ref.current; if (!c || !w) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = w * dpr; c.height = H * dpr;
    const g = c.getContext("2d")!; g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, H);
    const max = Math.max(1, ...bins.all);
    const bw = w / nb, ch = H - AXIS - 4;
    // sqrt scale so small days stay visible
    const hgt = (v: number) => (v ? Math.max(1.5, Math.sqrt(v / max) * ch) : 0);
    for (let k = 0; k < nb; k++) {
      const x = k * bw;
      g.fillStyle = "#2a2a2a"; g.fillRect(x, ch - hgt(bins.all[k]) + 2, Math.max(1, bw - 0.6), hgt(bins.all[k]));
      if (bins.sel[k]) { g.fillStyle = "#cfcfcf"; g.fillRect(x, ch - hgt(bins.sel[k]) + 2, Math.max(1, bw - 0.6), hgt(bins.sel[k])); }
    }
    const r = drag ? [Math.min(...drag), Math.max(...drag)] : range;
    if (r) {
      g.fillStyle = "rgba(0,0,0,.55)";
      g.fillRect(0, 0, tToX(r[0]), ch + 2); g.fillRect(tToX(r[1]), 0, w - tToX(r[1]), ch + 2);
      g.strokeStyle = "#ffaa00"; g.lineWidth = 1;
      g.strokeRect(tToX(r[0]) + 0.5, 0.5, tToX(r[1]) - tToX(r[0]), ch + 1);
    }
    if (cursor) {
      g.fillStyle = "rgba(74,158,255,.9)";
      g.fillRect(tToX(cursor[0]) - 1, 0, Math.max(2, tToX(cursor[1]) - tToX(cursor[0]) + 2), ch + 2);
    }
    // axis: years + months
    g.fillStyle = "#777"; g.font = "10px -apple-system, system-ui, sans-serif"; g.textBaseline = "top";
    const y0 = d(tMin).getUTCFullYear(), y1 = d(tMax).getUTCFullYear();
    const pxPerMonth = w / ((tMax - tMin) / (86400 * 30.44));
    for (let y = y0; y <= y1; y++) for (let m = 0; m < 12; m++) {
      const t = Date.UTC(y, m, 1) / 1000; if (t < tMin || t > tMax) continue;
      const x = tToX(t);
      if (m === 0) { g.fillStyle = "#555"; g.fillRect(x, 0, 1, ch + 6); if (x + 28 < w) { g.fillStyle = "#aaa"; g.fillText(String(y), x + 3, ch + 5); } }
      else if (pxPerMonth > 26) {
        g.fillStyle = "#3a3a3a"; g.fillRect(x, ch + 2, 1, 4);
        if (x + 22 < w) { g.fillStyle = "#666"; g.fillText(MONTHS[m], x + 2, ch + 5); }
      }
    }
    if (hoverX !== null && !drag) { g.fillStyle = "rgba(255,255,255,.5)"; g.fillRect(hoverX, 0, 1, ch + 2); }
  }, [bins, w, nb, range, drag, cursor, hoverX, tMin, tMax]);

  const local = (e: React.PointerEvent) => e.clientX - (ref.current?.getBoundingClientRect().left ?? 0);
  const down = useRef<number | null>(null);

  return (
    <div className="tl-hist">
      <canvas
        ref={ref} style={{ width: "100%", height: H, display: "block", cursor: "crosshair", touchAction: "none" }}
        onPointerDown={(e) => { (e.target as Element).setPointerCapture(e.pointerId); down.current = local(e); setDrag([xToT(local(e)), xToT(local(e))]); }}
        onPointerMove={(e) => { setHoverX(local(e)); if (down.current !== null) setDrag([xToT(down.current), xToT(local(e))]); }}
        onPointerLeave={() => setHoverX(null)}
        onPointerUp={(e) => {
          const x0 = down.current; down.current = null;
          if (x0 === null) return;
          setDrag(null);
          if (Math.abs(local(e) - x0) < 4) {
            const t = xToT(local(e));
            if (range && (t < range[0] || t > range[1])) onRange(null);
            onJump(t);
          } else {
            const a = xToT(Math.min(x0, local(e))), b = xToT(Math.max(x0, local(e)));
            onRange([a, b]);
          }
        }}
        aria-label="Timeline histogram: drag to select a date range, click to jump"
        role="slider"
      />
      <div className="tl-hist-label">
        {hoverX !== null && !drag ? fmtDate(xToT(hoverX)) :
          drag ? `${fmtDate(Math.min(...drag))} → ${fmtDate(Math.max(...drag))}` :
          range ? `${fmtDate(range[0])} → ${fmtDate(range[1])}` : "Drag to select a range · click to jump"}
        {range && <button className="link-btn" onClick={() => onRange(null)}>clear range</button>}
      </div>
    </div>
  );
}
