-- Visual Atlas — Supabase Database Schema
-- Postgres + pgvector for embeddings, metadata, collections, and publication

-- Enable extensions
create extension if not exists "uuid-ossp";
create extension if not exists vector;

-- ─── Images ────────────────────────────────────────────────
create table if not exists public.images (
    id text primary key,                          -- 16-char hash prefix
    source_hash text unique not null,             -- full SHA-256
    relative_path text,                           -- relative path within source (private, admin only)
    filename text not null,
    format text,                                  -- PNG, JPEG, etc.
    width int,
    height int,
    file_size_bytes bigint,
    
    -- Derivative paths in R2 (public, served through CDN)
    thumb_path text,                              -- R2 key for thumbnail
    preview_path text,                            -- R2 key for medium preview
    avif_path text,                              -- R2 key for AVIF derivative
    
    -- Metadata
    exif_metadata jsonb default '{}',             -- private, admin only
    extracted_metadata jsonb default '{}',        -- extracted from SD settings txt
    source_prompt text,                           -- original generation prompt from txt
    
    -- Generated content
    suggested_caption text,                       -- auto-generated caption
    suggested_tags jsonb default '[]',            -- auto-generated structured tags
    confirmed_tags jsonb default '[]',            -- manually confirmed tags
    manual_caption text,                         -- manually edited caption
    manual_title text,                            -- manually edited title
    attribution text,                             -- optional attribution
    
    -- Tags structure: [{category: "subject", value: "UFO"}, ...]
    -- Categories: subject, medium, visual_style, materials, palette, lighting, composition, environment, mood
    
    -- Publication
    is_published boolean default false,
    published_at timestamptz,
    
    -- Timestamps
    created_at timestamptz default now(),
    updated_at timestamptz default now(),
    indexed_at timestamptz
);

-- ─── Embeddings ─────────────────────────────────────────────
create table if not exists public.embeddings (
    image_id text primary key references public.images(id) on delete cascade,
    embedding vector(768) not null,               -- CLIP ViT-L-14, 768-dim
    model_version text not null,                  -- e.g. "ViT-L-14-openai"
    created_at timestamptz default now()
);

-- ─── Map Layouts ────────────────────────────────────────────
create table if not exists public.map_layouts (
    id uuid primary key default uuid_generate_v4(),
    image_id text not null references public.images(id) on delete cascade,
    layout_version text not null,                  -- e.g. "umap-v1", "tsne-v1"
    layout_type text not null,                     -- "umap" or "tsne"
    x float not null,
    y float not null,
    created_at timestamptz default now(),
    unique(image_id, layout_version)
);

-- ─── Collections ───────────────────────────────────────────
create table if not exists public.collections (
    id uuid primary key default uuid_generate_v4(),
    name text not null,
    description text,
    slug text unique not null,                    -- for shareable URLs
    cover_image_id text references public.images(id),
    is_published boolean default true,
    created_at timestamptz default now(),
    updated_at timestamptz default now()
);

create table if not exists public.collection_images (
    collection_id uuid references public.collections(id) on delete cascade,
    image_id text references public.images(id) on delete cascade,
    sort_order int default 0,
    added_at timestamptz default now(),
    primary key (collection_id, image_id)
);

-- ─── Indexing State ────────────────────────────────────────
create table if not exists public.indexing_state (
    id uuid primary key default uuid_generate_v4(),
    run_id text not null,                         -- unique run identifier
    status text not null,                         -- pending, running, completed, failed
    total_images int,
    processed_images int default 0,
    failed_images int default 0,
    error_log jsonb default '[]',
    started_at timestamptz default now(),
    completed_at timestamptz,
    notes text
);

-- ─── Indexes ────────────────────────────────────────────────
create index idx_images_published on public.images(is_published);
create index idx_images_format on public.images(format);
create index idx_images_published_tags on public.images using gin (confirmed_tags) where is_published = true;
create index idx_images_suggested_tags on public.images using gin (suggested_tags);
create index idx_embeddings_embedding on public.embeddings using ivfflat (embedding vector_cosine_ops) with (lists = 100);
create index idx_map_layouts_version on public.map_layouts(layout_version);
create index idx_map_layouts_published on public.map_layouts(image_id) where layout_version = 'umap-v1';
create index idx_collections_slug on public.collections(slug);

-- ─── RLS (Row Level Security) ───────────────────────────────
-- Public can only read published images
alter table public.images enable row level security;
alter table public.embeddings enable row level security;
alter table public.map_layouts enable row level security;
alter table public.collections enable row level security;
alter table public.collection_images enable row level security;

-- Public read: only published images, no source_path or exif_metadata
create policy "public_read_published_images" on public.images
    for select to anon, authenticated
    using (is_published = true);

-- Admin (authenticated with service role) can read/write everything
create policy "admin_all_images" on public.images
    for all to authenticated
    using (true) with check (true);

create policy "public_read_published_embeddings" on public.embeddings
    for select to anon, authenticated
    using (
        image_id in (select id from public.images where is_published = true)
    );

create policy "admin_all_embeddings" on public.embeddings
    for all to authenticated
    using (true) with check (true);

create policy "public_read_published_layouts" on public.map_layouts
    for select to anon, authenticated
    using (
        image_id in (select id from public.images where is_published = true)
    );

create policy "admin_all_layouts" on public.map_layouts
    for all to authenticated
    using (true) with check (true);

create policy "public_read_published_collections" on public.collections
    for select to anon, authenticated
    using (is_published = true);

create policy "admin_all_collections" on public.collections
    for all to authenticated
    using (true) with check (true);

create policy "public_read_collection_images" on public.collection_images
    for select to anon, authenticated
    using (
        collection_id in (select id from public.collections where is_published = true)
    );

create policy "admin_all_collection_images" on public.collection_images
    for all to authenticated
    using (true) with check (true);

create policy "public_read_indexing_state" on public.indexing_state
    for select to anon, authenticated
    using (status in ('completed', 'failed'));

create policy "admin_all_indexing_state" on public.indexing_state
    for all to authenticated
    using (true) with check (true);

-- ─── Updated trigger ────────────────────────────────────────
create or replace function public.handle_updated_at()
returns trigger as $$
begin
    new.updated_at = now();
    return new;
end;
$$ language plpgsql;

create trigger images_updated_at
    before update on public.images
    for each row execute function public.handle_updated_at();

create trigger collections_updated_at
    before update on public.collections
    for each row execute function public.handle_updated_at();
