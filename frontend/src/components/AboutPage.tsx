import { useEffect, useState } from "react";
import type { DatasetId } from "../lib/api";

const ORIGIN = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";

interface Props {
  onClose: () => void;
  onOpen: (d: DatasetId) => void;
}

/** Full-screen About page: who, what the two collections are, links. Counts are live. */
export function AboutPage({ onClose, onOpen }: Props) {
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [dl, setDl] = useState<Record<string, { file: string; count: number; bytes: number }>>({});
  useEffect(() => {
    fetch(`${ORIGIN}/api/downloads`).then((r) => r.json()).then(setDl).catch(() => {});
    fetch(`${ORIGIN}/api/datasets`).then((r) => r.json())
      .then((d) => setCounts(Object.fromEntries(d.datasets.map((x: { id: string; count: number }) => [x.id, x.count]))))
      .catch(() => {});
    const k = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);

  const n = (id: string, fallback: string) => (counts[id] ? counts[id].toLocaleString() : fallback);
  const total = counts.archive && counts.mood ? (counts.archive + counts.mood).toLocaleString() : "70,000";

  return (
    <div className="about-page" role="dialog" aria-modal="true" aria-labelledby="about-title">
      <button className="about-close" onClick={onClose} aria-label="Close about page">✕ Close</button>
      <article className="about-inner">
        <p className="about-kicker" id="about-title">DT ARCHIVE</p>
        <h1 className="about-name">Dylan Tull</h1>
        <p className="about-lede">
          Two visual archives side by side: the images I make with AI, and the images I have collected
          for over a decade. Together they are a record of how what I take in shapes what I put out.
        </p>

        <div className="about-sets">
          <section className="about-set">
            <div className="about-set-head">
              <h2>Archive</h2>
              <span className="about-count">{n("archive", "16,000+")} images · 2022 to now</span>
            </div>
            <p>
              A collection of AI imagery I have made over the past few years, from my first images with
              DALL·E up to the latest models.
            </p>
            <button className="about-open" onClick={() => onOpen("archive")}>Explore Archive →</button>
          </section>

          <section className="about-set">
            <div className="about-set-head">
              <h2>Mood</h2>
              <span className="about-count">{n("mood", "53,000+")} images · 2010 to now</span>
            </div>
            <p>
              A collection of curated images dating back to 2010. The things I have saved, studied and
              kept along the way: architecture, interiors, design, art, science fiction, ephemera.
            </p>
            <button className="about-open" onClick={() => onOpen("mood")}>Explore Mood →</button>
          </section>
        </div>

        <section className="about-why">
          <h2>Why both</h2>
          <p>
            Putting them side by side shows the correlation between the things I like and the things I
            make with AI. You can see how I have been influenced by what I have consumed over the years, and
            the collecting that led me to gather, and then make, tens of thousands of images.
          </p>
          <p>
            Every image is placed by visual similarity, so related work clusters together. Search either
            collection in plain language, filter by tags, or open the timeline to see how taste and output
            shift year by year. Try the same search in both tabs to see where they meet.
          </p>
        </section>

        <p className="about-meta">
          {total} images in total, organised with an open-source image model (CLIP) that reads
          what each image looks like. Captions and tags are generated automatically and may be imperfect.
        </p>

        <section className="about-downloads" aria-labelledby="dl-title">
          <h2 id="dl-title">Download</h2>
          <div className="about-dl-list">
            {([["all", "Everything"], ["archive", "Archive (AI)"], ["mood", "Mood"]] as const).map(([k, label]) => {
              const f = dl[k];
              return (
                <a key={k} className={`about-dl${f ? "" : " pending"}`} href={f ? `${ORIGIN}/downloads/${f.file}` : undefined} download>
                  <strong>↓ {label}</strong>
                  <span>{f ? `${f.count.toLocaleString()} images · ${(f.bytes / 1e9).toFixed(1)} GB · ZIP` : "preparing…"}</span>
                </a>
              );
            })}
          </div>
          <p className="about-dl-note">
            800px JPEGs with a metadata.csv of dates, captions and tags. Mood contains work by many
            other artists and photographers, shared for reference and study.
          </p>
        </section>

        <nav className="about-links" aria-label="Links">
          <a href="https://non.company" target="_blank" rel="noopener noreferrer">non.company <span aria-hidden>↗</span></a>
          <a href="https://dylantull.com" target="_blank" rel="noopener noreferrer">dylantull.com <span aria-hidden>↗</span></a>
        </nav>
      </article>
    </div>
  );
}
