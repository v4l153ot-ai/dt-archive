import { useMemo, useState } from "react";

const ORDER = ["subject", "visual_style", "mood", "medium", "environment", "palette", "lighting", "materials", "composition"];
const label = (c: string) => c.replace("_", " ");

interface Props {
  vocab: string[];               // "category:value"
  counts: Int32Array | null;     // facet counts within the current result set
  activeTags: Set<string>;
  onToggle: (tag: string) => void;
  onClear: () => void;
}

/** Horizontal tag bar: category tabs + chip strip. Counts update live with the filter. */
export function TagBar({ vocab, counts, activeTags, onToggle, onClear }: Props) {
  const byCat = useMemo(() => {
    const m: Record<string, { tag: string; value: string; i: number }[]> = {};
    vocab.forEach((tag, i) => {
      const [cat, ...rest] = tag.split(":");
      (m[cat] ??= []).push({ tag, value: rest.join(":"), i });
    });
    return m;
  }, [vocab]);

  const cats = useMemo(
    () => Object.keys(byCat).sort((a, b) => ((ORDER.indexOf(a) + 99) % 99) - ((ORDER.indexOf(b) + 99) % 99)),
    [byCat],
  );
  const [cat, setCat] = useState<string>("all");

  const chips = useMemo(() => {
    const list = cat === "all" ? cats.flatMap((c) => byCat[c]) : byCat[cat] ?? [];
    return list
      .map((c) => ({ ...c, n: counts ? counts[c.i] : 0 }))
      .filter((c) => c.n > 0 || activeTags.has(c.tag))
      .sort((a, b) => b.n - a.n);
  }, [cat, cats, byCat, counts, activeTags]);

  return (
    <div className="tagbar" role="toolbar" aria-label="Filter by tag">
      <div className="tagbar-cats">
        {["all", ...cats].map((c) => (
          <button key={c} className={cat === c ? "active" : ""} onClick={() => setCat(c)}>
            {c === "all" ? "All tags" : label(c)}
          </button>
        ))}
        {activeTags.size > 0 && (
          <button className="tagbar-clear" onClick={onClear}>Clear filters ✕</button>
        )}
      </div>
      <div className="tagbar-chips">
        {[...activeTags].map((t) => (
          <button key={"a-" + t} className="tchip active" onClick={() => onToggle(t)} title={label(t.split(":")[0])}>
            {t.split(":").slice(1).join(":")} <span aria-hidden>✕</span>
          </button>
        ))}
        {chips.filter((c) => !activeTags.has(c.tag)).map((c) => (
          <button key={c.tag} className="tchip" onClick={() => onToggle(c.tag)} title={label(c.tag.split(":")[0])}>
            {c.value}<span className="tchip-n">{c.n.toLocaleString()}</span>
          </button>
        ))}
      </div>
    </div>
  );
}
