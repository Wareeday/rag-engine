-- ============================================================================
--  Multi-tenant Hybrid RAG engine: schema + Row-Level Security + hybrid search
--  Works on plain PostgreSQL 15+ (pgvector) AND Supabase (paste in SQL Editor).
--  Idempotent: safe to run more than once.
-- ============================================================================

create extension if not exists vector;

-- ---------------------------------------------------------------------------
-- 1. Application role. The API connects as the owner/pooler user, then does
--    `SET LOCAL ROLE rag_app` + `set_config('app.tenant_id', ...)` inside every
--    transaction. rag_app has NO bypassrls, so RLS is always enforced for it.
-- ---------------------------------------------------------------------------
do $$
begin
  if not exists (select 1 from pg_roles where rolname = 'rag_app') then
    create role rag_app nologin;
  end if;
end $$;
grant rag_app to current_user;

-- ---------------------------------------------------------------------------
-- 2. Tables
-- ---------------------------------------------------------------------------
create table if not exists tenants (
  id          uuid primary key default gen_random_uuid(),
  name        text not null,
  created_at  timestamptz not null default now()
);

create table if not exists api_keys (
  id          uuid primary key default gen_random_uuid(),
  tenant_id   uuid not null references tenants(id) on delete cascade,
  key_hash    text not null unique,          -- sha256 of the key; plaintext is never stored
  label       text,
  created_at  timestamptz not null default now(),
  revoked_at  timestamptz
);

create table if not exists documents (
  id          uuid primary key default gen_random_uuid(),
  tenant_id   uuid not null references tenants(id) on delete cascade,
  filename    text not null,
  sha256      text not null,
  doc_type    text,
  page_count  int,
  status      text not null default 'processing' check (status in ('processing','ready','failed')),
  error       text,
  created_at  timestamptz not null default now(),
  unique (tenant_id, sha256),
  unique (id, tenant_id)                      -- target for composite FKs below
);

-- Full text of every page (used for page viewer + evidence verification)
create table if not exists pages (
  tenant_id    uuid not null,
  document_id  uuid not null,
  page_number  int  not null,
  text         text not null,
  ocr          boolean not null default false,
  primary key (document_id, page_number),
  foreign key (document_id, tenant_id) references documents(id, tenant_id) on delete cascade
);

create table if not exists chunks (
  id           bigint generated always as identity primary key,
  tenant_id    uuid not null,
  document_id  uuid not null,
  page_number  int  not null,                 -- exact page => exact citation
  chunk_index  int  not null,
  chunk_type   text not null default 'text',  -- 'text' | 'table'
  content      text not null,
  embedding    vector(384) not null,          -- must match EMBED_DIM
  fts          tsvector generated always as (to_tsvector('english', content)) stored,
  foreign key (document_id, tenant_id) references documents(id, tenant_id) on delete cascade
);

create table if not exists eval_runs (
  id           uuid primary key default gen_random_uuid(),
  tenant_id    uuid not null references tenants(id) on delete cascade,
  status       text not null default 'running' check (status in ('running','done','failed')),
  n_items      int,
  scores       jsonb,
  details      jsonb,
  error        text,
  created_at   timestamptz not null default now(),
  finished_at  timestamptz
);

-- ---------------------------------------------------------------------------
-- 3. Indexes
-- ---------------------------------------------------------------------------
create index if not exists chunks_tenant_doc_idx on chunks (tenant_id, document_id);
create index if not exists chunks_fts_idx        on chunks using gin (fts);
create index if not exists chunks_embedding_idx  on chunks using hnsw (embedding vector_cosine_ops);
create index if not exists documents_tenant_idx  on documents (tenant_id, created_at desc);

-- ---------------------------------------------------------------------------
-- 4. Row-Level Security: a row is visible only if tenant_id = app.tenant_id.
--    Fail-closed: if app.tenant_id is unset, current_tenant() is NULL and
--    nothing matches.
-- ---------------------------------------------------------------------------
create or replace function current_tenant() returns uuid
language sql stable as
$$ select nullif(current_setting('app.tenant_id', true), '')::uuid $$;

do $$
declare t text;
begin
  foreach t in array array['documents','pages','chunks','eval_runs'] loop
    execute format('alter table %I enable row level security', t);
    execute format('drop policy if exists tenant_isolation on %I', t);
    execute format($p$create policy tenant_isolation on %I for all to rag_app
                      using (tenant_id = current_tenant())
                      with check (tenant_id = current_tenant())$p$, t);
  end loop;
end $$;

-- tenants / api_keys: RLS on with no policy => rag_app can never read them.
alter table tenants  enable row level security;
alter table api_keys enable row level security;

grant usage on schema public to rag_app;
grant select, insert, update, delete on documents, pages, chunks, eval_runs to rag_app;

-- ---------------------------------------------------------------------------
-- 5. Hybrid search = vector (cosine, HNSW) + lexical (Postgres FTS, GIN)
--    fused with Reciprocal Rank Fusion. SECURITY INVOKER (default), so RLS
--    applies automatically: tenant A can never retrieve tenant B's chunks.
-- ---------------------------------------------------------------------------
create or replace function hybrid_search(
  query_text       text,
  query_embedding  vector(384),
  match_count      int      default 30,
  doc_ids          uuid[]   default null,
  rrf_k            int      default 60,
  semantic_weight  float8   default 1.0,
  lexical_weight   float8   default 1.0
)
returns table (
  chunk_id bigint, document_id uuid, filename text, page_number int,
  chunk_index int, chunk_type text, content text,
  vec_rank int, lex_rank int, rrf_score float8
)
language plpgsql
as $fn$
declare
  tsq tsquery;
begin
  -- pgvector >= 0.8: keep scanning HNSW until enough rows survive the RLS filter.
  -- Older versions don't know these settings -> ignore the error.
  begin
    perform set_config('hnsw.ef_search', '100', true);
    perform set_config('hnsw.iterative_scan', 'relaxed_order', true);
  exception when others then
    null;
  end;

  -- natural-language question -> OR-query ('total' | 'amount' | 'due')
  tsq := nullif(replace(plainto_tsquery('english', query_text)::text, '&', '|'), '')::tsquery;

  return query
  with vec as (
    select c.id, (row_number() over (order by c.embedding <=> query_embedding))::int as r
    from chunks c
    where doc_ids is null or c.document_id = any(doc_ids)
    order by c.embedding <=> query_embedding
    limit match_count * 2
  ),
  lex as (
    select c.id, (row_number() over (order by ts_rank_cd(c.fts, tsq, 32) desc))::int as r
    from chunks c
    where tsq is not null
      and c.fts @@ tsq
      and (doc_ids is null or c.document_id = any(doc_ids))
    order by ts_rank_cd(c.fts, tsq, 32) desc
    limit match_count * 2
  )
  select c.id, c.document_id, d.filename, c.page_number, c.chunk_index, c.chunk_type, c.content,
         v.r, l.r,
         (coalesce(semantic_weight / (rrf_k + v.r), 0) +
          coalesce(lexical_weight  / (rrf_k + l.r), 0))::float8 as s
  from vec v
  full outer join lex l on l.id = v.id
  join chunks c    on c.id = coalesce(v.id, l.id)
  join documents d on d.id = c.document_id
  order by s desc
  limit match_count;
end;
$fn$;

grant execute on function hybrid_search(text, vector, int, uuid[], int, float8, float8) to rag_app;
grant execute on function current_tenant() to rag_app;
