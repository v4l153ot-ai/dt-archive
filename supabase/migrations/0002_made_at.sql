-- Visual Atlas — when each image was made (best available signal)
alter table public.images add column if not exists made_at timestamptz;
alter table public.images add column if not exists made_at_source text;  -- filename | metadata | file
create index if not exists idx_images_made_at on public.images(made_at) where is_published = true;
