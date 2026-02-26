-- RAG-Esqueleto — Database Setup
-- Run once against your Supabase project (or any PostgreSQL 15+ with pgvector)
--
--   psql $DATABASE_URL -f sql/setup.sql
-- OR via Supabase Dashboard → SQL Editor

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================
-- TABLE: ai_embeddings
-- ============================================================

CREATE TABLE IF NOT EXISTS ai_embeddings (
  id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  organization_id INTEGER,                          -- NULL = shared pool
  source_type     TEXT NOT NULL,                    -- AiEmbeddingSourceType
  source_id       TEXT NOT NULL,
  content         TEXT NOT NULL,
  embedding       VECTOR(1024) NOT NULL,            -- voyage-3.5 dimensions
  chunk_index     INTEGER NOT NULL DEFAULT 0,
  metadata        JSONB NOT NULL DEFAULT '{}',
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Unique constraint: upsert by (org, source_type, source_id, chunk_index)
CREATE UNIQUE INDEX IF NOT EXISTS idx_ai_embeddings_upsert
  ON ai_embeddings (organization_id, source_type, source_id, chunk_index)
  WHERE organization_id IS NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS idx_ai_embeddings_upsert_shared
  ON ai_embeddings (source_type, source_id, chunk_index)
  WHERE organization_id IS NULL;

-- Lookup index for deleteBySource / deleteAllBySourceType
CREATE INDEX IF NOT EXISTS idx_ai_embeddings_source
  ON ai_embeddings (organization_id, source_type, source_id);

-- HNSW indexes for ANN search (partition by pool for performance)
CREATE INDEX IF NOT EXISTS idx_hnsw_tenant ON ai_embeddings
  USING hnsw (embedding vector_cosine_ops)
  WHERE organization_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_hnsw_shared ON ai_embeddings
  USING hnsw (embedding vector_cosine_ops)
  WHERE organization_id IS NULL;

-- ============================================================
-- RPC: ai_vector_search
-- ============================================================

CREATE OR REPLACE FUNCTION ai_vector_search(
  query_embedding       TEXT,
  match_org_id          INTEGER,
  match_limit           INTEGER DEFAULT 10,
  match_threshold       FLOAT   DEFAULT 0.7,
  filter_source_type    TEXT    DEFAULT NULL
)
RETURNS TABLE (
  id          UUID,
  content     TEXT,
  source_type TEXT,
  source_id   TEXT,
  metadata    JSONB,
  similarity  FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
  RETURN QUERY
  SELECT
    e.id,
    e.content,
    e.source_type,
    e.source_id,
    e.metadata,
    1 - (e.embedding <=> query_embedding::vector) AS similarity
  FROM ai_embeddings e
  WHERE e.organization_id = match_org_id
    AND (filter_source_type IS NULL OR e.source_type = filter_source_type)
    AND 1 - (e.embedding <=> query_embedding::vector) >= match_threshold
  ORDER BY e.embedding <=> query_embedding::vector
  LIMIT match_limit;
END;
$$;

-- ============================================================
-- RPC: ai_vector_search_hybrid (tenant + shared pool)
-- ============================================================

CREATE OR REPLACE FUNCTION ai_vector_search_hybrid(
  query_embedding       TEXT,
  match_org_id          INTEGER,
  match_limit           INTEGER DEFAULT 10,
  match_threshold       FLOAT   DEFAULT 0.7,
  filter_source_type    TEXT    DEFAULT NULL,
  include_shared        BOOLEAN DEFAULT TRUE
)
RETURNS TABLE (
  id          UUID,
  content     TEXT,
  source_type TEXT,
  source_id   TEXT,
  metadata    JSONB,
  similarity  FLOAT,
  pool_source TEXT
)
LANGUAGE plpgsql
AS $$
BEGIN
  RETURN QUERY
  (
    SELECT
      e.id,
      e.content,
      e.source_type,
      e.source_id,
      e.metadata,
      1 - (e.embedding <=> query_embedding::vector) AS similarity,
      'tenant'::TEXT AS pool_source
    FROM ai_embeddings e
    WHERE e.organization_id = match_org_id
      AND (filter_source_type IS NULL OR e.source_type = filter_source_type)
      AND 1 - (e.embedding <=> query_embedding::vector) >= match_threshold
    ORDER BY e.embedding <=> query_embedding::vector
    LIMIT match_limit
  )
  UNION ALL
  (
    SELECT
      e.id,
      e.content,
      e.source_type,
      e.source_id,
      e.metadata,
      1 - (e.embedding <=> query_embedding::vector) AS similarity,
      'shared'::TEXT AS pool_source
    FROM ai_embeddings e
    WHERE e.organization_id IS NULL
      AND include_shared = TRUE
      AND (filter_source_type IS NULL OR e.source_type = filter_source_type)
      AND 1 - (e.embedding <=> query_embedding::vector) >= match_threshold
    ORDER BY e.embedding <=> query_embedding::vector
    LIMIT match_limit
  )
  ORDER BY similarity DESC
  LIMIT match_limit;
END;
$$;

-- ============================================================
-- RPC: ai_upsert_embedding
-- ============================================================

CREATE OR REPLACE FUNCTION ai_upsert_embedding(
  p_org_id      INTEGER,
  p_source_type TEXT,
  p_source_id   TEXT,
  p_content     TEXT,
  p_embedding   TEXT,
  p_chunk_index INTEGER DEFAULT 0,
  p_metadata    JSONB   DEFAULT '{}'
)
RETURNS UUID
LANGUAGE plpgsql
AS $$
DECLARE
  v_id UUID;
BEGIN
  INSERT INTO ai_embeddings (
    organization_id, source_type, source_id, content, embedding, chunk_index, metadata, updated_at
  )
  VALUES (
    p_org_id, p_source_type, p_source_id, p_content, p_embedding::vector, p_chunk_index, p_metadata, NOW()
  )
  ON CONFLICT (organization_id, source_type, source_id, chunk_index)
    WHERE organization_id IS NOT NULL
  DO UPDATE SET
    content    = EXCLUDED.content,
    embedding  = EXCLUDED.embedding,
    metadata   = EXCLUDED.metadata,
    updated_at = NOW()
  RETURNING id INTO v_id;

  IF v_id IS NULL THEN
    INSERT INTO ai_embeddings (
      source_type, source_id, content, embedding, chunk_index, metadata, updated_at
    )
    VALUES (
      p_source_type, p_source_id, p_content, p_embedding::vector, p_chunk_index, p_metadata, NOW()
    )
    ON CONFLICT (source_type, source_id, chunk_index)
      WHERE organization_id IS NULL
    DO UPDATE SET
      content    = EXCLUDED.content,
      embedding  = EXCLUDED.embedding,
      metadata   = EXCLUDED.metadata,
      updated_at = NOW()
    RETURNING id INTO v_id;
  END IF;

  RETURN v_id;
END;
$$;

-- ============================================================
-- RPC: ai_batch_upsert_embeddings
-- ============================================================

CREATE OR REPLACE FUNCTION ai_batch_upsert_embeddings(
  p_rows JSONB
)
RETURNS UUID[]
LANGUAGE plpgsql
AS $$
DECLARE
  v_ids   UUID[] := '{}';
  v_row   JSONB;
  v_id    UUID;
BEGIN
  FOR v_row IN SELECT * FROM jsonb_array_elements(p_rows) LOOP
    SELECT ai_upsert_embedding(
      (v_row->>'organization_id')::INTEGER,
      v_row->>'source_type',
      v_row->>'source_id',
      v_row->>'content',
      v_row->>'embedding',
      COALESCE((v_row->>'chunk_index')::INTEGER, 0),
      COALESCE((v_row->'metadata')::JSONB, '{}')
    ) INTO v_id;
    v_ids := v_ids || v_id;
  END LOOP;
  RETURN v_ids;
END;
$$;

-- ============================================================
-- RPC: ai_delete_source_embeddings
-- ============================================================

CREATE OR REPLACE FUNCTION ai_delete_source_embeddings(
  p_org_id      INTEGER,
  p_source_type TEXT,
  p_source_id   TEXT
)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
  v_count INTEGER;
BEGIN
  DELETE FROM ai_embeddings
  WHERE (
    (p_org_id IS NULL AND organization_id IS NULL) OR
    (p_org_id IS NOT NULL AND organization_id = p_org_id)
  )
  AND source_type = p_source_type
  AND source_id   = p_source_id;

  GET DIAGNOSTICS v_count = ROW_COUNT;
  RETURN v_count;
END;
$$;

-- ============================================================
-- RPC: ai_count_by_source_type
-- ============================================================

CREATE OR REPLACE FUNCTION ai_count_by_source_type(
  p_org_id INTEGER
)
RETURNS TABLE (source_type TEXT, count BIGINT)
LANGUAGE plpgsql
AS $$
BEGIN
  RETURN QUERY
  SELECT e.source_type, COUNT(*) AS count
  FROM ai_embeddings e
  WHERE e.organization_id = p_org_id
  GROUP BY e.source_type;
END;
$$;
