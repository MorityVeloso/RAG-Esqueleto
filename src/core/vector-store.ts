/**
 * Vector Store - pgvector Client
 *
 * Cliente para busca vetorial usando pgvector no Supabase.
 *
 * - P95 latência: ~60ms
 * - Two-pool: tenant (org_id = N) + shared (org_id = NULL)
 * - Tenant isolation garantida via RPC
 */

import { createClient, type SupabaseClient } from "@supabase/supabase-js";

import { executeTransaction } from "../lib/db";
import { logger } from "../lib/logger";

import type { VectorSearchResult, VectorSearchHybridResult, AiEmbeddingSourceType } from "../types/ai";

let supabaseAdmin: SupabaseClient | null = null;

function getSupabaseAdmin(): SupabaseClient {
  if (!supabaseAdmin) {
    const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
    const serviceKey = process.env.SUPABASE_SERVICE_ROLE_KEY;

    if (!url || !serviceKey) {
      throw new Error("Supabase environment variables not configured");
    }

    supabaseAdmin = createClient(url, serviceKey, {
      auth: { persistSession: false },
    });
  }
  return supabaseAdmin;
}

// ============================================
// TYPES
// ============================================

export interface VectorStoreConfig {
  defaultLimit?: number;
  defaultThreshold?: number;
}

export interface SearchOptions {
  limit?: number;
  threshold?: number;
  sourceType?: AiEmbeddingSourceType;
}

export interface SearchHybridOptions extends SearchOptions {
  includeShared?: boolean;
}

export interface UpsertEmbeddingParams {
  organizationId: number | null;
  sourceType: AiEmbeddingSourceType;
  sourceId: string;
  content: string;
  embedding: number[];
  chunkIndex?: number;
  metadata?: Record<string, unknown>;
}

export interface VectorStoreStats {
  totalEmbeddings: number;
  bySourceType: Record<string, number>;
}

// ============================================
// VECTOR STORE CLASS
// ============================================

export class VectorStore {
  private config: Required<VectorStoreConfig>;

  constructor(config: VectorStoreConfig = {}) {
    this.config = {
      defaultLimit: config.defaultLimit ?? 10,
      defaultThreshold: config.defaultThreshold ?? 0.7,
    };
  }

  async search(
    embedding: number[],
    organizationId: number,
    options: SearchOptions = {}
  ): Promise<VectorSearchResult[]> {
    const startTime = Date.now();
    const limit = options.limit ?? this.config.defaultLimit;
    const threshold = options.threshold ?? this.config.defaultThreshold;

    try {
      const supabase = getSupabaseAdmin();

      const { data, error } = await supabase.rpc("ai_vector_search", {
        query_embedding: `[${embedding.join(",")}]`,
        match_org_id: organizationId,
        match_limit: limit,
        match_threshold: threshold,
        filter_source_type: options.sourceType ?? null,
      });

      if (error) {
        logger.error("Vector search error", { error: error.message, organizationId });
        throw new Error(`Vector search failed: ${error.message}`);
      }

      const latencyMs = Date.now() - startTime;
      logger.info("Vector search completed", {
        organizationId,
        resultsCount: data?.length ?? 0,
        latencyMs,
        threshold,
      });

      return (data ?? []).map((row: Record<string, unknown>) => ({
        id: row.id as string,
        content: row.content as string,
        sourceType: row.source_type as string,
        sourceId: row.source_id as string | null,
        metadata: (row.metadata as Record<string, unknown>) ?? {},
        similarity: row.similarity as number,
      }));
    } catch (error) {
      logger.error("Vector search failed", {
        error: error instanceof Error ? error.message : "Unknown error",
        organizationId,
      });
      throw error;
    }
  }

  async searchHybrid(
    embedding: number[],
    organizationId: number,
    options: SearchHybridOptions = {}
  ): Promise<VectorSearchHybridResult[]> {
    const startTime = Date.now();
    const limit = options.limit ?? this.config.defaultLimit;
    const threshold = options.threshold ?? this.config.defaultThreshold;
    const includeShared = options.includeShared ?? true;

    try {
      const supabase = getSupabaseAdmin();

      const { data, error } = await supabase.rpc("ai_vector_search_hybrid", {
        query_embedding: `[${embedding.join(",")}]`,
        match_org_id: organizationId,
        match_limit: limit,
        match_threshold: threshold,
        filter_source_type: options.sourceType ?? null,
        include_shared: includeShared,
      });

      if (error) {
        logger.error("Hybrid vector search error", { error: error.message, organizationId });
        throw new Error(`Hybrid vector search failed: ${error.message}`);
      }

      const latencyMs = Date.now() - startTime;
      logger.info("Hybrid vector search completed", {
        organizationId,
        resultsCount: data?.length ?? 0,
        includeShared,
        latencyMs,
      });

      return (data ?? []).map((row: Record<string, unknown>) => ({
        id: row.id as string,
        content: row.content as string,
        sourceType: row.source_type as string,
        sourceId: row.source_id as string | null,
        metadata: (row.metadata as Record<string, unknown>) ?? {},
        similarity: row.similarity as number,
        poolSource: row.pool_source as "tenant" | "shared",
      }));
    } catch (error) {
      logger.error("Hybrid vector search failed", {
        error: error instanceof Error ? error.message : "Unknown error",
        organizationId,
      });
      throw error;
    }
  }

  async upsert(params: UpsertEmbeddingParams): Promise<string> {
    const startTime = Date.now();

    try {
      const supabase = getSupabaseAdmin();

      const { data, error } = await supabase.rpc("ai_upsert_embedding", {
        p_org_id: params.organizationId,
        p_source_type: params.sourceType,
        p_source_id: params.sourceId,
        p_content: params.content,
        p_embedding: `[${params.embedding.join(",")}]`,
        p_chunk_index: params.chunkIndex ?? 0,
        p_metadata: params.metadata ?? {},
      });

      if (error) {
        logger.error("Embedding upsert error", { error: error.message });
        throw new Error(`Embedding upsert failed: ${error.message}`);
      }

      const latencyMs = Date.now() - startTime;
      logger.info("Embedding upserted", {
        id: data,
        sourceType: params.sourceType,
        sourceId: params.sourceId,
        latencyMs,
      });

      return data as string;
    } catch (error) {
      logger.error("Embedding upsert failed", {
        error: error instanceof Error ? error.message : "Unknown error",
      });
      throw error;
    }
  }

  async batchUpsert(embeddings: UpsertEmbeddingParams[]): Promise<string[]> {
    if (embeddings.length === 0) return [];

    const RPC_BATCH_SIZE = 20;
    const CONCURRENCY = 3;
    const MAX_RETRIES = 2;
    const INTER_ROUND_DELAY_MS = 100;
    const startTime = Date.now();

    const results: string[] = [];
    const errors: Array<{ batchIndex: number; error: string }> = [];

    const isRetryable = (msg: string) =>
      msg.includes("timeout") ||
      msg.includes("canceling") ||
      msg.includes("CONNECT") ||
      msg.includes("Failed query") ||
      msg.includes("DbHandler");

    const batches: UpsertEmbeddingParams[][] = [];
    for (let i = 0; i < embeddings.length; i += RPC_BATCH_SIZE) {
      batches.push(embeddings.slice(i, i + RPC_BATCH_SIZE));
    }

    const supabase = getSupabaseAdmin();

    for (let round = 0; round < batches.length; round += CONCURRENCY) {
      const roundBatches = batches.slice(round, round + CONCURRENCY);

      const promises = roundBatches.map(async (batch, idx) => {
        const batchIndex = round + idx;
        const payload = batch.map((e) => ({
          organization_id: e.organizationId,
          source_type: e.sourceType,
          source_id: e.sourceId,
          content: e.content,
          embedding: `[${e.embedding.join(",")}]`,
          chunk_index: e.chunkIndex ?? 0,
          metadata: e.metadata ?? {},
        }));

        for (let attempt = 0; attempt <= MAX_RETRIES; attempt++) {
          try {
            const { data, error } = await supabase.rpc("ai_batch_upsert_embeddings", {
              p_rows: payload,
            });

            if (error) throw new Error(error.message);
            return (data as string[]) ?? [];
          } catch (err) {
            const msg = err instanceof Error ? err.message : "Unknown error";

            if (isRetryable(msg) && attempt < MAX_RETRIES) {
              const backoff = (attempt + 1) * 2000;
              logger.warn("Batch upsert RPC retrying", { batchIndex, attempt: attempt + 1, backoff, error: msg });
              await new Promise((r) => setTimeout(r, backoff));
              continue;
            }

            errors.push({ batchIndex, error: msg });
            return [];
          }
        }

        return [];
      });

      const roundResults = await Promise.all(promises);
      for (const ids of roundResults) results.push(...ids);

      if (round + CONCURRENCY < batches.length) {
        await new Promise((r) => setTimeout(r, INTER_ROUND_DELAY_MS));
      }
    }

    const latencyMs = Date.now() - startTime;

    if (errors.length > 0) {
      logger.warn("Batch upsert partial failures", {
        totalCount: embeddings.length,
        successCount: results.length,
        failedBatches: errors.length,
        errors: errors.slice(0, 3),
        latencyMs,
      });
    } else {
      logger.info("Batch upsert completed", {
        totalCount: embeddings.length,
        successCount: results.length,
        batchCount: batches.length,
        latencyMs,
      });
    }

    return results;
  }

  async deleteBySource(
    organizationId: number | null,
    sourceType: AiEmbeddingSourceType,
    sourceId: string
  ): Promise<number> {
    try {
      const supabase = getSupabaseAdmin();

      const { data, error } = await supabase.rpc("ai_delete_source_embeddings", {
        p_org_id: organizationId,
        p_source_type: sourceType,
        p_source_id: sourceId,
      });

      if (error) {
        logger.error("Delete embeddings error", { error: error.message });
        throw new Error(`Delete embeddings failed: ${error.message}`);
      }

      logger.info("Embeddings deleted", { organizationId, sourceType, sourceId, deletedCount: data });
      return data as number;
    } catch (error) {
      logger.error("Delete embeddings failed", {
        error: error instanceof Error ? error.message : "Unknown error",
      });
      throw error;
    }
  }

  /**
   * Deletar TODOS os embeddings de um source_type (e pool).
   * Usado antes de reindex para limpar entradas órfãs.
   * Usa postgres-js direto para controle de statement_timeout.
   */
  async deleteAllBySourceType(
    organizationId: number | null,
    sourceType: AiEmbeddingSourceType
  ): Promise<number> {
    const DELETE_TIMEOUT_MS = 30_000;

    try {
      let deleted = 0;

      await executeTransaction(async (tx) => {
        await tx.unsafe(`SET LOCAL statement_timeout = '${DELETE_TIMEOUT_MS}'`);

        let result;
        if (organizationId === null) {
          result = await tx`DELETE FROM ai_embeddings WHERE source_type = ${sourceType} AND organization_id IS NULL`;
        } else {
          result = await tx`DELETE FROM ai_embeddings WHERE source_type = ${sourceType} AND organization_id = ${organizationId}`;
        }

        deleted = result.count ?? result.length ?? 0;
      });

      logger.info("All embeddings deleted for source type", { organizationId, sourceType, deletedCount: deleted });
      return deleted;
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Unknown error";
      const isTimeout = msg.includes("statement timeout") || msg.includes("canceling");
      logger.warn("Delete all by source type failed", {
        sourceType,
        organizationId,
        reason: isTimeout ? "timeout (30s)" : msg,
      });
      return 0;
    }
  }

  async getStats(organizationId: number): Promise<VectorStoreStats> {
    try {
      const supabase = getSupabaseAdmin();

      const { count: totalCount, error: countError } = await supabase
        .from("ai_embeddings")
        .select("*", { count: "exact", head: true })
        .eq("organization_id", organizationId);

      if (countError) throw new Error(`Get stats failed: ${countError.message}`);

      const { data: byTypeData, error: byTypeError } = await supabase
        .rpc("ai_count_by_source_type", { p_org_id: organizationId });

      const bySourceType: Record<string, number> = {};

      if (!byTypeError && byTypeData) {
        for (const row of byTypeData) {
          bySourceType[row.source_type as string] = row.count as number;
        }
      } else {
        const { data: fallbackData } = await supabase
          .from("ai_embeddings")
          .select("source_type")
          .eq("organization_id", organizationId);

        if (fallbackData) {
          for (const row of fallbackData) {
            const type = row.source_type as string;
            bySourceType[type] = (bySourceType[type] ?? 0) + 1;
          }
        }
      }

      return { totalEmbeddings: totalCount ?? 0, bySourceType };
    } catch (error) {
      logger.error("Get stats failed", {
        error: error instanceof Error ? error.message : "Unknown error",
      });
      throw error;
    }
  }

  async healthCheck(): Promise<boolean> {
    try {
      const supabase = getSupabaseAdmin();
      const { error } = await supabase.from("ai_embeddings").select("id").limit(1);
      if (error && error.message.includes("does not exist")) return false;
      return true;
    } catch {
      return false;
    }
  }
}

// ============================================
// SINGLETON
// ============================================

let vectorStoreInstance: VectorStore | null = null;

export function getVectorStore(config?: VectorStoreConfig): VectorStore {
  if (!vectorStoreInstance) {
    vectorStoreInstance = new VectorStore(config);
  }
  return vectorStoreInstance;
}

export function createVectorStore(config?: VectorStoreConfig): VectorStore {
  return new VectorStore(config);
}
