// Visual Atlas — API client and types

export interface ImageResult {
  image_id: string;
  score: number;
}

export interface SearchResponse {
  query: string;
  results: ImageResult[];
  total: number;
  limit: number;
  offset: number;
}

export interface SimilarResponse {
  image_id: string;
  results: ImageResult[];
}

export interface LayoutResponse {
  layout_type: string;
  version: string;
  image_ids: string[];
  coords: number[][];
  count: number;
  dim: number;
}

export interface ImageMetadata {
  id: string;
  filename: string;
  thumb_url: string;
  preview_url: string;
  width: number;
  height: number;
  suggested_caption?: string;
  suggested_tags?: Array<{ category: string; value: string }>;
  source_prompt?: string;
  made_at?: string | null;
  made_at_source?: string | null;
}

export interface TagInfo {
  value: string;
  count: number;
}

export interface TagsResponse {
  tags: Record<string, TagInfo[]>;
}

const ORIGIN = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";
const MEDIA_ROOT = import.meta.env.VITE_DERIVATIVES_BASE ?? "http://localhost:8000/media";

export type DatasetId = "archive" | "mood";
export const DATASETS: { id: DatasetId; label: string }[] = [
  { id: "archive", label: "Archive" },
  { id: "mood", label: "Mood" },
];

let current: DatasetId =
  (new URLSearchParams(location.search).get("set") as DatasetId) === "mood" ? "mood" : "archive";
let API_BASE = `${ORIGIN}/api/${current}`;
export let DERIVATIVES_BASE = `${MEDIA_ROOT}/${current}`;

export function setDataset(d: DatasetId) {
  current = d;
  API_BASE = `${ORIGIN}/api/${d}`;
  DERIVATIVES_BASE = `${MEDIA_ROOT}/${d}`;
}
export const getDataset = () => current;
/** Attachment download of a published image (800px preview, metadata stripped). */
export const getDownloadUrl = (id: string) => `${API_BASE}/download/${id}`;

export function getThumbUrl(imageId: string): string {
  const prefix = imageId.substring(0, 2);
  return `${DERIVATIVES_BASE}/${prefix}/${imageId}_thumb.jpg`;
}

export function getPreviewUrl(imageId: string): string {
  const prefix = imageId.substring(0, 2);
  return `${DERIVATIVES_BASE}/${prefix}/${imageId}_preview.jpg`;
}

export async function searchImages(
  query: string,
  limit = 50,
  offset = 0
): Promise<SearchResponse> {
  const res = await fetch(`${API_BASE}/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, limit, offset }),
  });
  if (!res.ok) throw new Error(`Search failed: ${res.statusText}`);
  return res.json();
}

export async function findSimilar(
  imageId: string,
  limit = 20
): Promise<SimilarResponse> {
  const res = await fetch(`${API_BASE}/similar`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_id: imageId, limit }),
  });
  if (!res.ok) throw new Error(`Similar failed: ${res.statusText}`);
  return res.json();
}

export async function getLayout(
  layoutType: "umap" | "tsne" = "umap",
  dim: 2 | 3 = 2
): Promise<LayoutResponse> {
  const res = await fetch(
    `${API_BASE}/layout?layout_type=${layoutType}&dim=${dim}`
  );
  if (!res.ok) throw new Error(`Layout fetch failed: ${res.statusText}`);
  return res.json();
}

export async function getTags(): Promise<TagsResponse> {
  const res = await fetch(`${API_BASE}/tags`);
  if (!res.ok) throw new Error(`Tags fetch failed: ${res.statusText}`);
  return res.json();
}

export interface TagIndex {
  vocab: string[]; // "category:value"
  items: Record<string, number[]>;
}

export async function getTagIndex(): Promise<TagIndex> {
  const res = await fetch(`${API_BASE}/tags/index`);
  if (!res.ok) throw new Error(`Tag index failed: ${res.statusText}`);
  return res.json();
}

/** id -> [unix seconds of local wall-clock time, source f|m|d] */
export type TimelineIndex = Record<string, [number, "f" | "m" | "d"]>;

export async function getTimeline(): Promise<TimelineIndex> {
  const res = await fetch(`${API_BASE}/timeline`);
  if (!res.ok) throw new Error(`Timeline failed: ${res.statusText}`);
  return (await res.json()).items;
}

export async function filterByTags(
  tags: string[]
): Promise<{ image_ids: string[]; count: number }> {
  const res = await fetch(`${API_BASE}/images/filter`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(tags),
  });
  if (!res.ok) throw new Error(`Filter failed: ${res.statusText}`);
  return res.json();
}

export async function getImagesByIds(
  imageIds: string[]
): Promise<Record<string, ImageMetadata>> {
  if (!imageIds.length) return {};
  const res = await fetch(`${API_BASE}/images/by_ids`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(imageIds),
  });
  if (!res.ok) throw new Error(`Images fetch failed: ${res.statusText}`);
  const data = await res.json();
  return data.images;
}

export async function getHealth(): Promise<Record<string, unknown>> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(`Health check failed: ${res.statusText}`);
  return res.json();
}
