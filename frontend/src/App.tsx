import { useState, useEffect, useCallback, useRef, useMemo } from "react";
import { AtlasView, type Arrangement } from "./components/AtlasView";
import { SearchBar } from "./components/SearchBar";
import { DetailPanel } from "./components/DetailPanel";
import { TagFilter } from "./components/TagFilter";
import { TagBar } from "./components/TagBar";
import { GalleryView } from "./components/GalleryView";
import { TimelineView, type Granularity } from "./components/TimelineView";
import { Timeline3D, type TimelineShape } from "./components/Timeline3D";
import { AboutPage } from "./components/AboutPage";
import type { AtlasManifest } from "./lib/atlasEngine";
import {
  searchImages,
  findSimilar,
  getLayout,
  getTagIndex,
  getTimeline,
  type TagIndex,
  type TimelineIndex,
  getThumbUrl,
  getPreviewUrl,
  DERIVATIVES_BASE,
  DATASETS,
  setDataset,
  type DatasetId,
  type LayoutResponse,
} from "./lib/api";

type Mode = "2d" | "3d";
type Surface = "map" | "gallery" | "timeline";
type LayoutType = "umap" | "tsne";

function Explorer({ dataset, onDataset }: { dataset: DatasetId; onDataset: (d: DatasetId) => void }) {
  const [manifest, setManifest] = useState<AtlasManifest | null>(null);
  const [layouts, setLayouts] = useState<Record<string, LayoutResponse>>({});
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const qs = new URLSearchParams(location.search);
  const mode: Mode = "3d";  // 2D view removed — map is always 3D
  const [layoutType, setLayoutType] = useState<LayoutType>(qs.get("layout") === "umap" ? "umap" : "tsne");
  const [arrangement, setArrangement] = useState<Arrangement>(
    (["scatter", "grid", "layers"] as const).find((a) => a === qs.get("view")) ?? "scatter",
  );
  const [imageScale, setImageScale] = useState(1);
  const [surface, setSurface] = useState<Surface>(
    qs.get("view") === "gallery" ? "gallery" : qs.get("view") === "timeline" ? "timeline" : "map",
  );
  const [timeline, setTimeline] = useState<TimelineIndex | null>(null);
  const [granularity, setGranularity] = useState<Granularity>((qs.get("by") as Granularity) || "day");
  const [newestFirst, setNewestFirst] = useState(qs.get("order") !== "oldest");
  const [tlStyle, setTlStyle] = useState<"3d" | "list">(qs.get("tl") === "list" ? "list" : "3d");
  const [tlShape, setTlShape] = useState<TimelineShape>(qs.get("shape") === "spiral" ? "spiral" : "ribbon");
  const [dateRange, setDateRange] = useState<[number, number] | null>(() => {
    const f = qs.get("from"), t = qs.get("to");
    return f && t ? [Date.parse(f + "T00:00:00Z") / 1000, Date.parse(t + "T23:59:59Z") / 1000] : null;
  });
  const [rowHeight, setRowHeight] = useState(220);
  const [tagIndex, setTagIndex] = useState<TagIndex | null>(null);

  const [searchQuery, setSearchQuery] = useState("");
  const [searchIds, setSearchIds] = useState<string[] | null>(null);
  const [activeTags, setActiveTags] = useState<Set<string>>(
    () => new Set((new URLSearchParams(location.search).get("tags") || "").split(",").filter(Boolean)),
  );
  const [searching, setSearching] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(
    () => new URLSearchParams(location.search).get("image"),
  );
  const [showAbout, setShowAbout] = useState(() => new URLSearchParams(location.search).has("about"));
  const searchTimeout = useRef<number>(0);
  const barRef = useRef<HTMLElement>(null);
  useEffect(() => {
    const el = barRef.current; if (!el) return;
    const set = () => document.documentElement.style.setProperty("--bar-h", `${Math.ceil(el.getBoundingClientRect().height)}px`);
    set(); const ro = new ResizeObserver(set); ro.observe(el); return () => ro.disconnect();
  });

  // Load atlas manifest + all layouts
  useEffect(() => {
    fetch(`${DERIVATIVES_BASE}/atlas/manifest.json`)
      .then((r) => { if (!r.ok) throw new Error(`manifest ${r.status}`); return r.json(); })
      .then(setManifest)
      .catch((e) => setLoadErr(String(e)));
    getTagIndex().then(setTagIndex).catch(() => {});
    getTimeline().then(setTimeline).catch(() => {});
    (["tsne", "umap"] as const).forEach((t) =>
      ([3, 2] as const).forEach((d) =>
        getLayout(t, d)
          .then((l) => setLayouts((prev) => ({ ...prev, [`${t}-${d}`]: l })))
          .catch(() => {}),
      ),
    );
  }, []);

  // Shareable URL: image + view state
  useEffect(() => {
    const u = new URL(location.href);
    const set = (k: string, v: string | null, def?: string) =>
      v && v !== def ? u.searchParams.set(k, v) : u.searchParams.delete(k);
    set("set", dataset, "archive");
    set("q", searchQuery.trim() || null);
    set("image", selectedId);
    if (showAbout) u.searchParams.set("about", ""); else u.searchParams.delete("about");
    set("layout", layoutType, "tsne");
    set("view", surface === "map" ? arrangement : surface, "scatter");
    const iso = (t: number) => new Date(t * 1000).toISOString().slice(0, 10);
    set("from", dateRange ? iso(dateRange[0]) : null);
    set("to", dateRange ? iso(dateRange[1]) : null);
    set("by", surface === "timeline" ? granularity : null, "day");
    set("order", surface === "timeline" && tlStyle === "list" && !newestFirst ? "oldest" : null);
    set("tl", surface === "timeline" && tlStyle === "list" ? "list" : null);
    set("shape", surface === "timeline" && tlStyle === "3d" && tlShape === "spiral" ? "spiral" : null);
    set("tags", Array.from(activeTags).join(","), "");
    history.replaceState(null, "", u);
  }, [selectedId, mode, layoutType, arrangement, activeTags, surface, dateRange, granularity, newestFirst, tlStyle, tlShape, showAbout, dataset, searchQuery]);

  // Tag filter (client-side, AND across selected tags) — instant
  const tagIds = useMemo(() => {
    if (!tagIndex || activeTags.size === 0) return null;
    const want = [...activeTags].map((t) => tagIndex.vocab.indexOf(t)).filter((i) => i >= 0);
    if (!want.length) return new Set<string>();
    const out = new Set<string>();
    for (const [id, tags] of Object.entries(tagIndex.items)) {
      if (want.every((w) => tags.includes(w))) out.add(id);
    }
    return out;
  }, [tagIndex, activeTags]);

  // Date-range filter (from timeline scrubber) — applies to every view
  const dateIds = useMemo(() => {
    if (!dateRange || !timeline) return null;
    const out = new Set<string>();
    for (const [id, [t]] of Object.entries(timeline)) if (t >= dateRange[0] && t <= dateRange[1]) out.add(id);
    return out;
  }, [dateRange, timeline]);

  // Combined visibility = search ∩ tags ∩ dates
  const visibleIds = useMemo(() => {
    const sets = [searchIds ? new Set(searchIds) : null, tagIds, dateIds].filter(Boolean) as Set<string>[];
    if (!sets.length) return null;
    sets.sort((a, b) => a.size - b.size);
    const [first, ...rest] = sets;
    const out = new Set<string>();
    for (const id of first) if (rest.every((r) => r.has(id))) out.add(id);
    return out;
  }, [searchIds, tagIds, dateIds]);

  const rankedIds = useMemo(
    () => (searchIds ? searchIds.filter((id) => (!tagIds || tagIds.has(id)) && (!dateIds || dateIds.has(id))) : null),
    [searchIds, tagIds, dateIds],
  );

  // Facet counts: how many images in the current result set carry each tag
  const tagCounts = useMemo(() => {
    if (!tagIndex) return null;
    const c = new Int32Array(tagIndex.vocab.length);
    for (const [id, tags] of Object.entries(tagIndex.items)) {
      if (visibleIds && !visibleIds.has(id)) continue;
      for (const t of tags) c[t]++;
    }
    return c;
  }, [tagIndex, visibleIds]);

  // Gallery order: search rank if searching, else similarity (UMAP) order
  const galleryIds = useMemo(() => {
    if (rankedIds) return rankedIds;
    const L = layouts["umap-2"];
    if (!L) return [];
    const order = L.image_ids.map((id, i) => ({ id, x: L.coords[i][0], y: L.coords[i][1] }));
    const ys = order.map((o) => o.y), minY = Math.min(...ys), maxY = Math.max(...ys);
    const bands = 60;
    order.sort((a, b) => {
      const ba = Math.floor(((a.y - minY) / (maxY - minY || 1)) * bands);
      const bb = Math.floor(((b.y - minY) / (maxY - minY || 1)) * bands);
      return ba - bb || (ba % 2 ? b.x - a.x : a.x - b.x); // boustrophedon keeps neighbours adjacent
    });
    const seen = new Set<string>();
    const ids = order.map((o) => o.id).filter((id) => (seen.has(id) ? false : (seen.add(id), true)));
    return visibleIds ? ids.filter((id) => visibleIds.has(id)) : ids;
  }, [rankedIds, visibleIds, layouts]);

  const timelineIds = useMemo(() => {
    const base = tagIndex ? Object.keys(tagIndex.items) : galleryIds;
    const sets = [searchIds ? new Set(searchIds) : null, tagIds].filter(Boolean) as Set<string>[];
    return sets.length ? base.filter((id) => sets.every((st) => st.has(id))) : base;
  }, [tagIndex, galleryIds, searchIds, tagIds]);
  const allTimelineIds = useMemo(() => (tagIndex ? Object.keys(tagIndex.items) : []), [tagIndex]);

  const initialQ = useRef(new URLSearchParams(location.search).get("q") || "");
  const handleSearch = useCallback((q: string) => {
    setSearchQuery(q);
    clearTimeout(searchTimeout.current);
    if (!q.trim()) { setSearchIds(null); return; }
    searchTimeout.current = window.setTimeout(async () => {
      setSearching(true);
      try {
        const res = await searchImages(q, 300);
        setSearchIds(res.results.map((r) => r.image_id));
      } catch (e) { console.error(e); }
      finally { setSearching(false); }
    }, 350);
  }, []);

  const handleMoreLikeThis = useCallback(async (id: string) => {
    setSearching(true);
    try {
      const res = await findSimilar(id, 150);
      setSearchIds([id, ...res.results.map((r) => r.image_id)]);
      setSearchQuery("");
      setSelectedId(id);
    } catch (e) { console.error(e); }
    finally { setSearching(false); }
  }, []);

  const toggleTag = useCallback((t: string) => {
    setActiveTags((prev) => {
      const n = new Set(prev);
      n.has(t) ? n.delete(t) : n.add(t);
      return n;
    });
  }, []);

  const resetAll = useCallback(() => {
    setDateRange(null);
    setActiveTags(new Set());
    setSearchIds(null);
    setSearchQuery("");
  }, []);

  // keyboard: Esc closes detail / resets
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return;
      if (e.key === "Escape") { if (showAbout) setShowAbout(false); else if (selectedId) setSelectedId(null); else resetAll(); }
      if (e.key === "1") { setSurface("map"); setArrangement("scatter"); }
      if (e.key === "2") { setSurface("map"); setArrangement("grid"); }
      if (e.key === "3" || e.key === "l") { setSurface("map"); setArrangement("layers"); }
      if (e.key === "4" || e.key === "g") setSurface("gallery");
      if (e.key === "5" || e.key === "t") setSurface("timeline");
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [selectedId, resetAll, showAbout]);

  // run a search carried in the URL (?q=…) once on load
  useEffect(() => {
    if (initialQ.current) { handleSearch(initialQ.current); initialQ.current = ""; }
  }, [handleSearch]);


  const layoutKey = `${layoutType}-${mode === "3d" && arrangement !== "layers" ? 3 : 2}`;
  const engineMode = arrangement === "layers" ? "layers" : mode;
  const ready = manifest && layouts["umap-2"] && layouts[layoutKey];
  const total = tagIndex ? Object.keys(tagIndex.items).length : manifest ? Object.keys(manifest.items).length : 0;
  const shown = visibleIds ? visibleIds.size : total;

  return (
    <div className="app">
      <header className="topbar" ref={barRef}>
        <div className="topbar-left">
          <h1 className="logo"><button className="logo-btn" onClick={() => setShowAbout(false)}>DT ARCHIVE</button></h1>
          <nav className="ds-tabs" aria-label="Collection">
            {DATASETS.map((d) => (
              <button key={d.id} className={d.id === dataset ? "active" : ""} aria-current={d.id === dataset ? "page" : undefined}
                onClick={() => d.id !== dataset && onDataset(d.id)}>{d.label}</button>
            ))}
          </nav>
          <span className="collection-info">
            {ready ? (visibleIds ? `${shown.toLocaleString()} / ${total.toLocaleString()}` : `${total.toLocaleString()} images`) : "loading…"}
          </span>
        </div>
        <SearchBar value={searchQuery} onChange={handleSearch} loading={searching} />
        <div className="topbar-right">
          {surface === "map" && <>
          
          <div className="seg" role="group" aria-label="Layout">
            {(["tsne", "umap"] as const).map((t) => (
              <button key={t} className={layoutType === t ? "active" : ""} onClick={() => setLayoutType(t)}>
                {t === "umap" ? "UMAP" : "t-SNE"}
              </button>
            ))}
          </div>
          </>}
          <div className="seg" role="group" aria-label="View">
            {([["scatter", "Map"], ["layers", "Layers"], ["grid", "Grid"]] as const).map(([a, label]) => (
              <button key={a} className={surface === "map" && arrangement === a ? "active" : ""}
                onClick={() => { setSurface("map"); setArrangement(a); }}>{label}</button>
            ))}
            <button className={surface === "gallery" ? "active" : ""} onClick={() => setSurface("gallery")}>Gallery</button>
            <button className={surface === "timeline" ? "active" : ""} onClick={() => setSurface("timeline")}>Timeline</button>
          </div>
          {surface === "timeline" && <>
            <div className="seg" role="group" aria-label="Timeline style">
              <button className={tlStyle === "3d" ? "active" : ""} onClick={() => setTlStyle("3d")}>3D</button>
              <button className={tlStyle === "list" ? "active" : ""} onClick={() => setTlStyle("list")}>List</button>
            </div>
            {tlStyle === "3d" && (
              <div className="seg" role="group" aria-label="Timeline shape">
                <button className={tlShape === "ribbon" ? "active" : ""} onClick={() => setTlShape("ribbon")}>Ribbon</button>
                <button className={tlShape === "spiral" ? "active" : ""} onClick={() => setTlShape("spiral")}>Spiral</button>
              </div>
            )}
            <div className="seg" role="group" aria-label="Group by">
              {(["day", "month", "year"] as const).map((g) => (
                <button key={g} className={granularity === g ? "active" : ""} onClick={() => setGranularity(g)}>
                  {g[0].toUpperCase() + g.slice(1)}
                </button>
              ))}
            </div>
            {tlStyle === "list" && (
              <button className="seg-solo" onClick={() => setNewestFirst(!newestFirst)} title="Sort order">
                {newestFirst ? "Newest first ↓" : "Oldest first ↑"}
              </button>
            )}
          </>}
          {!(surface === "timeline" && tlStyle === "3d") && <label className="size-ctl" title="Image size">
            <span>Size</span>
            {surface === "map" ? (
              <input type="range" min={0.4} max={3} step={0.05} value={imageScale}
                onChange={(e) => setImageScale(parseFloat(e.target.value))} />
            ) : (
              <input type="range" min={110} max={480} step={10} value={rowHeight}
                onChange={(e) => setRowHeight(parseInt(e.target.value))} />
            )}
          </label>}
          <button className="about-btn" onClick={() => setShowAbout(true)}>About</button>
        </div>
      </header>

      {surface !== "map" && tagIndex && (
        <TagBar vocab={tagIndex.vocab} counts={tagCounts} activeTags={activeTags} onToggle={toggleTag} onClear={resetAll} />
      )}

      <div className="main-content">
        {surface === "timeline" && tlStyle === "3d" ? (
          manifest && timeline && allTimelineIds.length ? (
            <Timeline3D
              manifest={manifest}
              base={DERIVATIVES_BASE}
              engineIds={allTimelineIds}
              ids={timelineIds}
              timeline={timeline}
              range={dateRange}
              onRange={setDateRange}
              granularity={granularity}
              shape={tlShape}
              selectedId={selectedId}
              onSelect={setSelectedId}
              onDeselect={() => setSelectedId(null)}
              thumbUrl={getThumbUrl}
              previewUrl={getPreviewUrl}
            />
          ) : <div className="loading">Loading timeline…</div>
        ) : surface === "timeline" ? (
          manifest && timeline ? (
            <TimelineView
              ids={timelineIds}
              allIds={allTimelineIds}
              timeline={timeline}
              manifest={manifest}
              range={dateRange}
              onRange={setDateRange}
              granularity={granularity}
              newestFirst={newestFirst}
              rowHeight={Math.min(rowHeight, 260)}
              selectedId={selectedId}
              onSelect={setSelectedId}
              thumbUrl={getThumbUrl}
              previewUrl={getPreviewUrl}
            />
          ) : <div className="loading">Loading timeline…</div>
        ) : surface === "gallery" ? (
          manifest ? (
            <GalleryView
              ids={galleryIds}
              manifest={manifest}
              selectedId={selectedId}
              rowHeight={rowHeight}
              subtitle={`${galleryIds.length.toLocaleString()} images${searchQuery ? ` · “${searchQuery}”` : ""}${activeTags.size ? ` · ${activeTags.size} tag filter${activeTags.size > 1 ? "s" : ""}` : ""} · ${rankedIds ? "ranked by relevance" : "ordered by visual similarity"}`}
              onSelect={setSelectedId}
              thumbUrl={getThumbUrl}
              previewUrl={getPreviewUrl}
            />
          ) : <div className="loading">Loading…</div>
        ) : ready ? (
          <AtlasView
            manifest={manifest!}
            base={DERIVATIVES_BASE}
            layouts={layouts}
            layoutKey={layoutKey}
            mode={engineMode}
            arrangement={arrangement}
            visibleIds={visibleIds}
            rankedIds={rankedIds}
            selectedId={selectedId}
            imageScale={imageScale}
            onSelect={setSelectedId}
            onDeselect={() => setSelectedId(null)}
            thumbUrl={getThumbUrl}
            previewUrl={getPreviewUrl}
          />
        ) : (
          <div className="loading">{loadErr ? (dataset === "mood" ? "The Mood collection is still being indexed — check back shortly." : `Failed to load atlas: ${loadErr}`) : "Loading atlas…"}</div>
        )}

        {surface === "map" && <TagFilter activeTags={activeTags} onToggle={toggleTag} onClear={resetAll} />}

        {surface === "map" && (visibleIds || activeTags.size > 0) && (
          <button className="reset-pill" onClick={resetAll}>
            Showing {shown.toLocaleString()} — Reset ✕
          </button>
        )}

        {surface === "map" && <div className="hint">
          {arrangement === "layers" ? "Scroll to fly in / out · drag or arrow keys to move · images stay facing you" : "Drag to orbit · right-drag to pan · scroll to zoom"} · click an image · Esc reset
        </div>}
      </div>

      {showAbout && <AboutPage onClose={() => setShowAbout(false)} onOpen={(d) => { setShowAbout(false); onDataset(d); }} />}

      {selectedId && (
        <DetailPanel
          imageId={selectedId}
          onClose={() => setSelectedId(null)}
          onMoreLikeThis={handleMoreLikeThis}
          onSelect={setSelectedId}
          getPreviewUrl={getPreviewUrl}
          getThumbUrl={getThumbUrl}
        />
      )}
    </div>
  );
}

/* ─── Collection switcher ───────────────────────────────────────
   Each collection keeps its own view state (mode, tags, search, timeline…) in memory,
   so switching tabs and back returns to where you were. */
const savedViews: Partial<Record<DatasetId, string>> = {};

function App() {
  const [dataset, setDs] = useState<DatasetId>(() =>
    new URLSearchParams(location.search).get("set") === "mood" ? "mood" : "archive",
  );
  setDataset(dataset); // module-level API/media base for this collection

  const currentRef = useRef(dataset);
  currentRef.current = dataset;
  // side effects kept out of the state updater (StrictMode may run updaters twice)
  const switchTo = useCallback((d: DatasetId) => {
    const cur = currentRef.current;
    if (d === cur) return;
    savedViews[cur] = location.search;
    const restore = savedViews[d] ?? (d === "archive" ? "" : `?set=${d}`);
    history.replaceState(null, "", location.pathname + restore);
    setDataset(d);
    setDs(d);
  }, []);

  useEffect(() => {
    document.title = dataset === "archive" ? "DT ARCHIVE" : `DT ARCHIVE — ${DATASETS.find((x) => x.id === dataset)?.label}`;
  }, [dataset]);

  return <Explorer key={dataset} dataset={dataset} onDataset={switchTo} />;
}

export default App;
