import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { AtlasManifest } from "../lib/atlasEngine";

interface Props {
  ids: string[];                 // already filtered + ordered
  manifest: AtlasManifest;
  selectedId: string | null;
  rowHeight: number;
  subtitle: string;
  onSelect: (id: string) => void;
  thumbUrl: (id: string) => string;
  previewUrl: (id: string) => string;
}

interface Tile { id: string; x: number; w: number }
interface Row { top: number; h: number; tiles: Tile[] }

const GAP = 6;
const OVERSCAN = 900;

/** Justified-row gallery, virtualized: only on-screen rows are in the DOM. */
export function GalleryView({ ids, manifest, selectedId, rowHeight, subtitle, onSelect, thumbUrl, previewUrl }: Props) {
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

  // new result set → back to top
  useEffect(() => { scrollRef.current?.scrollTo({ top: 0 }); setScrollTop(0); }, [ids]);

  const { rows, total } = useMemo(() => {
    const rows: Row[] = [];
    if (width <= 0) return { rows, total: 0 };
    let top = 0, cur: { id: string; ar: number }[] = [], sumAr = 0;
    const flush = (last: boolean) => {
      if (!cur.length) return;
      const gaps = GAP * (cur.length - 1);
      let h = (width - gaps) / sumAr;
      if (last && h > rowHeight * 1.3) h = rowHeight; // don't blow up a short final row
      let x = 0;
      const tiles = cur.map((c) => { const w = c.ar * h; const t = { id: c.id, x, w }; x += w + GAP; return t; });
      rows.push({ top, h, tiles });
      top += h + GAP;
      cur = []; sumAr = 0;
    };
    for (const id of ids) {
      const it = manifest.items[id];
      const ar = it ? Math.min(3, Math.max(0.33, it[3] / it[4])) : 1;
      cur.push({ id, ar });
      sumAr += ar;
      if (sumAr * rowHeight + GAP * (cur.length - 1) >= width) flush(false);
    }
    flush(true);
    return { rows, total: top };
  }, [ids, manifest, width, rowHeight]);

  // binary search first visible row
  const visible = useMemo(() => {
    const lo = scrollTop - OVERSCAN, hi = scrollTop + viewH + OVERSCAN;
    let a = 0, b = rows.length;
    while (a < b) { const m = (a + b) >> 1; if (rows[m].top + rows[m].h < lo) a = m + 1; else b = m; }
    const out: Row[] = [];
    for (let i = a; i < rows.length && rows[i].top < hi; i++) out.push(rows[i]);
    return out;
  }, [rows, scrollTop, viewH]);

  const raf = useRef(0);
  const onScroll = () => {
    cancelAnimationFrame(raf.current);
    raf.current = requestAnimationFrame(() => setScrollTop(scrollRef.current?.scrollTop ?? 0));
  };

  const hiDpi = rowHeight * (window.devicePixelRatio || 1) > 210;

  return (
    <div className="gallery-scroll" ref={scrollRef} onScroll={onScroll}>
      <div className="gallery-sub">{subtitle}</div>
      <div className="gallery-canvas" style={{ height: total }}>
        {visible.map((r) =>
          r.tiles.map((t) => (
            <button
              key={t.id}
              className={`g-tile${selectedId === t.id ? " selected" : ""}`}
              style={{ top: r.top, left: t.x, width: t.w, height: r.h, backgroundImage: `url(${thumbUrl(t.id)})` }}
              onClick={() => onSelect(t.id)}
              aria-label={`Open image ${t.id}`}
            >
              {hiDpi && <img src={previewUrl(t.id)} alt="" loading="lazy" decoding="async" />}
            </button>
          )),
        )}
      </div>
      {!ids.length && <div className="gallery-empty">No images match these filters.</div>}
    </div>
  );
}
