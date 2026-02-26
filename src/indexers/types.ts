/**
 * RAG Indexer Types
 *
 * Tipos compartilhados para o sistema de indexação RAG.
 * Suporta two-tier: tenant (org_id = N) e shared (org_id = NULL).
 */

import type { AiEmbeddingSourceType } from "../types/ai";

export type IndexerPool = "tenant" | "shared";

export interface IndexerContext {
  organizationId: number | null;
  userId?: number;
  pool: IndexerPool;
}

export interface IndexResult {
  sourceType: AiEmbeddingSourceType;
  sourceId: string;
  chunksIndexed: number;
  tokensUsed: number;
  latencyMs: number;
  pool: IndexerPool;
}

export interface DeleteResult {
  sourceType: AiEmbeddingSourceType;
  sourceId: string;
  chunksDeleted: number;
}

export interface IndexerConfig {
  sourceType: AiEmbeddingSourceType;
  pool: IndexerPool;
  chunkSize?: number;
  chunkOverlap?: number;
  excludeFields?: string[];
}

export interface BatchResult {
  sourceType: string;
  pool: string;
  indexed: number;
  errors: number;
  total: number;
  durationMs: number;
}

export interface ProgressCallback {
  (progress: {
    current: number;
    total: number;
    percentage: number;
    currentItem?: string;
  }): void;
}
