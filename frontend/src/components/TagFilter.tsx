import { useState, useEffect } from "react";
import { getTags, type TagInfo } from "../lib/api";

interface TagFilterProps {
  activeTags: Set<string>;
  onToggle: (tag: string) => void;
  onClear: () => void;
}

export function TagFilter({ activeTags, onToggle, onClear }: TagFilterProps) {
  const [tagsByCategory, setTagsByCategory] = useState<Record<string, TagInfo[]>>({});
  const [expanded, setExpanded] = useState(false);
  // collapsed to a button on first load; remembered for the session
  const [open, setOpen] = useState(() => sessionStorage.getItem("tagsOpen") === "1");
  useEffect(() => { sessionStorage.setItem("tagsOpen", open ? "1" : "0"); }, [open]);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    getTags()
      .then((res) => {
        setTagsByCategory(res.tags);
        setLoaded(true);
      })
      .catch(() => setLoaded(true));
  }, []);

  if (!loaded) return null;

  const ORDER = ["subject", "visual_style", "mood", "medium", "environment", "palette", "lighting", "materials", "composition"];
  const categories = Object.keys(tagsByCategory).sort(
    (a, b) => (ORDER.indexOf(a) + 99) % 99 - (ORDER.indexOf(b) + 99) % 99,
  );
  if (!categories.length) return null;

  const showCats = expanded ? categories : categories.slice(0, 3);

  if (!open) {
    return (
      <button className="tag-filter-toggle" onClick={() => setOpen(true)} aria-expanded={false} aria-controls="tag-filter-panel">
        <span className="tag-filter-toggle-icon" aria-hidden>☰</span> Tags
        {activeTags.size > 0 && <span className="tag-filter-toggle-count">{activeTags.size}</span>}
      </button>
    );
  }

  return (
    <div className="tag-filter-panel" id="tag-filter-panel" role="region" aria-label="Tag filters"
      onKeyDown={(e) => { if (e.key === "Escape") { e.stopPropagation(); setOpen(false); } }}>
      <div className="tag-filter-header">
        <span className="tag-filter-title">Tags</span>
        {activeTags.size > 0 && (
          <button className="tag-clear-btn" onClick={onClear}>
            Clear ({activeTags.size})
          </button>
        )}
        <button
          className="tag-expand-btn"
          onClick={() => setExpanded(!expanded)}
        >
          {expanded ? "− Less" : "+ More"}
        </button>
        <button className="tag-filter-close" onClick={() => setOpen(false)} aria-label="Close tags" title="Close">✕</button>
      </div>

      {showCats.map((cat) => (
        <div key={cat} className="tag-category">
          <span className="tag-category-name">{cat.replace("_", " ")}</span>
          <div className="tag-chips">
            {tagsByCategory[cat].slice(0, 12).map((tag) => {
              const tagKey = `${cat}:${tag.value}`;
              const active = activeTags.has(tagKey);
              return (
                <button
                  key={tagKey}
                  className={`tag-chip ${active ? "active" : ""}`}
                  onClick={() => onToggle(tagKey)}
                >
                  {tag.value}
                  <span className="tag-count">{tag.count}</span>
                </button>
              );
            })}
          </div>
        </div>
      ))}
    </div>
  );
}
