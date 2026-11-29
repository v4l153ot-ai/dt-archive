import { useState, useEffect } from "react";
import { findSimilar, getImagesByIds, getDownloadUrl, type ImageMetadata } from "../lib/api";

interface DetailPanelProps {
  imageId: string;
  onClose: () => void;
  onMoreLikeThis: (id: string) => void;
  onSelect: (id: string) => void;
  getPreviewUrl: (id: string) => string;
  getThumbUrl: (id: string) => string;
}

export function DetailPanel({
  imageId, onClose, onMoreLikeThis, onSelect, getPreviewUrl, getThumbUrl,
}: DetailPanelProps) {
  const [similar, setSimilar] = useState<{ image_id: string; score: number }[]>([]);
  const [meta, setMeta] = useState<ImageMetadata | null>(null);
  const [showPrompt, setShowPrompt] = useState(false);
  const [big, setBig] = useState(false);

  useEffect(() => { setBig(false); }, [imageId]);
  useEffect(() => {
    if (!big) return;
    // capture phase so Esc closes the lightbox only (not the selection)
    const k = (e: KeyboardEvent) => { if (e.key === "Escape") { e.stopImmediatePropagation(); e.preventDefault(); setBig(false); } };
    window.addEventListener("keydown", k, true);
    return () => window.removeEventListener("keydown", k, true);
  }, [big]);

  useEffect(() => {
    setMeta(null);
    setSimilar([]);
    getImagesByIds([imageId]).then((m) => setMeta(m[imageId] ?? null)).catch(() => {});
    findSimilar(imageId, 12).then((r) => setSimilar(r.results)).catch(() => {});
  }, [imageId]);

  const tags = meta?.suggested_tags ?? [];

  return (
    <aside className="detail-panel" aria-label="Image details">
      <div className="detail-header">
        <span className="detail-id">{imageId}</span>
        <button className="detail-close" onClick={onClose} aria-label="Close">✕</button>
      </div>

      <div className="detail-preview">
        <button className="detail-preview-btn" onClick={() => setBig(true)} aria-label="View image larger" title="View larger">
          <img src={getPreviewUrl(imageId)} alt={meta?.suggested_caption || imageId} />
        </button>
      </div>

      {meta?.suggested_caption && <p className="detail-caption">{meta.suggested_caption.split(". Original prompt:")[0]}</p>}

      {tags.length > 0 && (
        <div className="detail-tags">
          {tags.map((t) => (
            <span key={t.category + t.value} className="detail-tag" title={t.category}>
              {t.value}
            </span>
          ))}
          <span className="detail-tag-note">suggested</span>
        </div>
      )}

      {meta && (
        <div className="detail-meta">
          {meta.width}×{meta.height}
          {meta.made_at && (
            <span title={meta.made_at_source === "file" ? "From the file's creation date" : `From ${meta.made_at_source}`}>
              {new Date(meta.made_at + "Z").toLocaleString(undefined, { timeZone: "UTC", dateStyle: "medium", timeStyle: "short" })}
              {meta.made_at_source === "file" ? " (file date)" : ""}
            </span>
          )}
          {meta.source_prompt && (
            <button className="link-btn" onClick={() => setShowPrompt(!showPrompt)}>
              {showPrompt ? "hide prompt" : "show prompt"}
            </button>
          )}
        </div>
      )}
      {showPrompt && meta?.source_prompt && <p className="detail-prompt">{meta.source_prompt}</p>}

      <div className="detail-actions">
        <button className="detail-download detail-view-large" onClick={() => setBig(true)}>⤢ View larger</button>
        <a className="detail-download" href={getDownloadUrl(imageId)} download>
          ↓ Download image
        </a>
      </div>

      <button className="more-like-this" onClick={() => onMoreLikeThis(imageId)}>
        Show more like this on the map →
      </button>

      <div className="detail-similar">
        <h3>Similar</h3>
        <div className="similar-grid">
          {similar.map((s) => (
            <button key={s.image_id} className="similar-item" onClick={() => onSelect(s.image_id)}>
              <img src={getThumbUrl(s.image_id)} alt="" loading="lazy" />
              <span className="similar-score">{s.score.toFixed(2)}</span>
            </button>
          ))}
        </div>
      </div>
      {big && (
        <div className="lightbox" role="dialog" aria-label="Image viewer" onClick={() => setBig(false)}>
          <img src={getPreviewUrl(imageId)} alt={meta?.suggested_caption || imageId} onClick={(e) => e.stopPropagation()} />
          <button className="lightbox-close" onClick={() => setBig(false)} aria-label="Close">✕</button>
          {meta?.suggested_caption && <div className="lightbox-cap">{meta.suggested_caption.split(". Original prompt:")[0]}</div>}
        </div>
      )}
    </aside>
  );
}
