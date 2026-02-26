/**
 * Base Indexer - Classe abstrata para indexadores RAG
 *
 * Cada indexer concreto herda desta classe e implementa:
 * - fetchData(): busca dados da fonte
 * - formatContent(): converte para texto indexável
 *
 * Responsabilidades:
 * - Feature flag check
 * - Error handling (nunca throw — log e retorna null)
 * - Logging padronizado
 * - Delegação para RAGEngine.indexDocument()
 * - Batch reindex com HNSW drop/recreate
 */

import { executeSQL } from "../lib/db";
import { isFeatureEnabled } from "../lib/feature-flags";
import { logger } from "../lib/logger";

import { getEmbeddingsService } from "../core/embeddings";
import { getRAGEngine } from "../core/rag-engine";
import { getVectorStore, type UpsertEmbeddingParams } from "../core/vector-store";

import type {
  IndexerConfig,
  IndexerContext,
  IndexResult,
  DeleteResult,
  BatchResult,
  ProgressCallback,
} from "./types";
import type { AiEmbeddingSourceType } from "../types/ai";

export abstract class BaseIndexer {
  protected config: Required<IndexerConfig>;

  constructor(config: IndexerConfig) {
    this.config = {
      sourceType: config.sourceType,
      pool: config.pool,
      chunkSize: config.chunkSize ?? 2048,
      chunkOverlap: config.chunkOverlap ?? 410,
      excludeFields: config.excludeFields ?? [],
    };
  }

  get sourceType(): AiEmbeddingSourceType {
    return this.config.sourceType;
  }

  get pool() {
    return this.config.pool;
  }

  protected abstract fetchData(
    id: string | number,
    ctx: IndexerContext
  ): Promise<Record<string, unknown> | null>;

  protected abstract formatContent(data: Record<string, unknown>): string;

  protected buildMetadata(
    _data: Record<string, unknown>,
    ctx: IndexerContext
  ): Record<string, unknown> {
    return {
      pool: ctx.pool,
      userId: ctx.userId,
      indexedAt: new Date().toISOString(),
    };
  }

  async index(id: string | number, ctx: IndexerContext): Promise<IndexResult | null> {
    const startTime = Date.now();

    const enabled = await isFeatureEnabled("AI_INDEXING_ENABLED");
    if (!enabled) return null;

    try {
      const data = await this.fetchData(id, ctx);
      if (!data) {
        logger.warn("Indexer: entity not found", { sourceType: this.config.sourceType, id });
        return null;
      }

      const content = this.formatContent(data);
      if (!content || content.trim().length < 10) {
        logger.warn("Indexer: content too short, skipping", {
          sourceType: this.config.sourceType,
          id,
          contentLength: content?.length ?? 0,
        });
        return null;
      }

      const ragEngine = getRAGEngine();
      const sourceId = String(id);

      const ids = await ragEngine.indexDocument({
        content,
        sourceType: this.config.sourceType,
        sourceId,
        organizationId: ctx.organizationId,
        metadata: this.buildMetadata(data, ctx),
      });

      const latencyMs = Date.now() - startTime;

      const result: IndexResult = {
        sourceType: this.config.sourceType,
        sourceId,
        chunksIndexed: ids.length,
        tokensUsed: Math.ceil(content.length / 3.5),
        latencyMs,
        pool: ctx.pool,
      };

      logger.info("Indexer: document indexed", { ...result });
      return result;
    } catch (error) {
      logger.error("Indexer: indexing failed", {
        error: error instanceof Error ? error.message : "Unknown error",
        sourceType: this.config.sourceType,
        id,
        pool: ctx.pool,
      });
      return null;
    }
  }

  async delete(id: string | number, ctx: IndexerContext): Promise<DeleteResult | null> {
    try {
      const ragEngine = getRAGEngine();
      const sourceId = String(id);

      const deletedCount = await ragEngine.removeDocument(
        ctx.organizationId,
        this.config.sourceType,
        sourceId
      );

      const result: DeleteResult = {
        sourceType: this.config.sourceType,
        sourceId,
        chunksDeleted: deletedCount,
      };

      logger.info("Indexer: document removed", { ...result });
      return result;
    } catch (error) {
      logger.error("Indexer: deletion failed", {
        error: error instanceof Error ? error.message : "Unknown error",
        sourceType: this.config.sourceType,
        id,
      });
      return null;
    }
  }

  // ============================================
  // BATCH REINDEX
  // ============================================

  protected async countAll(_ctx: IndexerContext): Promise<number> {
    throw new Error(`countAll not implemented for ${this.config.sourceType}`);
  }

  protected async fetchPage(
    _offset: number,
    _limit: number,
    _ctx: IndexerContext
  ): Promise<Record<string, unknown>[]> {
    throw new Error(`fetchPage not implemented for ${this.config.sourceType}`);
  }

  protected async beforeIndexAll(_ctx: IndexerContext): Promise<void> {
    // Default: no-op
  }

  /**
   * Drop HNSW indexes before bulk insert.
   * Bulk INSERT is 50-100x faster without HNSW maintenance.
   */
  private async dropHnswIndexes(): Promise<void> {
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        await executeSQL("DROP INDEX IF EXISTS idx_hnsw_shared");
        await executeSQL("DROP INDEX IF EXISTS idx_hnsw_tenant");
        logger.info("Indexer: HNSW indexes dropped for bulk insert");
        return;
      } catch (error) {
        const msg = error instanceof Error ? error.message : "Unknown error";
        if (attempt < 3 && (msg.includes("Failed query") || msg.includes("DbHandler"))) {
          logger.warn(`Indexer: drop HNSW retry (${attempt}/3)`, { error: msg });
          await new Promise((r) => setTimeout(r, 2000 * attempt));
          continue;
        }
        logger.warn("Indexer: failed to drop HNSW indexes", { error: msg });
        return;
      }
    }
  }

  /**
   * Recreate HNSW indexes after bulk insert.
   */
  private async recreateHnswIndexes(): Promise<void> {
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        await executeSQL("SET statement_timeout = '600000'");
        await executeSQL(`
          CREATE INDEX IF NOT EXISTS idx_hnsw_shared ON ai_embeddings
          USING hnsw (embedding vector_cosine_ops)
          WHERE organization_id IS NULL
        `);
        await executeSQL(`
          CREATE INDEX IF NOT EXISTS idx_hnsw_tenant ON ai_embeddings
          USING hnsw (embedding vector_cosine_ops)
          WHERE organization_id IS NOT NULL
        `);
        await executeSQL("SET statement_timeout = '0'");
        logger.info("Indexer: HNSW indexes recreated after bulk insert");
        return;
      } catch (error) {
        const msg = error instanceof Error ? error.message : "Unknown error";
        try { await executeSQL("SET statement_timeout = '0'"); } catch { /* ignore */ }
        if (attempt < 3 && (msg.includes("Failed query") || msg.includes("DbHandler"))) {
          logger.warn(`Indexer: recreate HNSW retry (${attempt}/3)`, { error: msg });
          await new Promise((r) => setTimeout(r, 3000 * attempt));
          continue;
        }
        logger.error("Indexer: failed to recreate HNSW indexes", { error: msg });
        return;
      }
    }
  }

  async indexAll(
    ctx: IndexerContext,
    onProgress?: ProgressCallback,
    signal?: AbortSignal
  ): Promise<BatchResult> {
    const startTime = Date.now();
    const PAGE_SIZE = 200;
    const MAX_CONCURRENCY = 1;

    const enabled = await isFeatureEnabled("AI_INDEXING_ENABLED");
    if (!enabled) {
      return { sourceType: this.config.sourceType, pool: ctx.pool, indexed: 0, errors: 0, total: 0, durationMs: 0 };
    }

    let indexed = 0;
    let errors = 0;
    let total = 0;

    try {
      onProgress?.({ current: 0, total: 0, percentage: 0 });
      await this.beforeIndexAll(ctx);
      onProgress?.({ current: 0, total: 0, percentage: 0 });

      total = await this.countAll(ctx);
      onProgress?.({ current: 0, total, percentage: 0 });

      if (total === 0) {
        return { sourceType: this.config.sourceType, pool: ctx.pool, indexed: 0, errors: 0, total: 0, durationMs: Date.now() - startTime };
      }

      logger.info("Indexer: batch reindex started", {
        sourceType: this.config.sourceType,
        pool: ctx.pool,
        total,
        concurrency: MAX_CONCURRENCY,
      });

      await this.dropHnswIndexes();

      const embeddingsService = getEmbeddingsService();
      const vectorStore = getVectorStore();

      const pageOffsets: number[] = [];
      for (let offset = 0; offset < total; offset += PAGE_SIZE) {
        pageOffsets.push(offset);
      }

      const processPage = async (offset: number): Promise<{ indexed: number; errors: number }> => {
        const items = await this.fetchPage(offset, PAGE_SIZE, ctx);
        if (items.length === 0) return { indexed: 0, errors: 0 };

        const validItems: Array<{ content: string; sourceId: string; data: Record<string, unknown> }> = [];
        let pageErrors = 0;

        for (const item of items) {
          try {
            const sanitized = this.sanitizeData(item);
            const content = this.formatContent(sanitized);
            if (!content || content.trim().length < 10) continue;

            const sourceId = String(item.id ?? item.code ?? `${offset}-${validItems.length}`);
            validItems.push({ content, sourceId, data: item });
          } catch {
            pageErrors++;
          }
        }

        if (validItems.length === 0) return { indexed: 0, errors: pageErrors };

        const texts = validItems.map((v) => v.content);
        const batchResult = await embeddingsService.embedBatch(texts, { skipCache: true });

        const upsertParams: UpsertEmbeddingParams[] = validItems.map((v, i) => ({
          organizationId: ctx.organizationId,
          sourceType: this.config.sourceType,
          sourceId: v.sourceId,
          content: v.content,
          embedding: batchResult.embeddings[i]!,
          chunkIndex: 0,
          metadata: this.buildMetadata(v.data, ctx),
        }));

        const ids = await vectorStore.batchUpsert(upsertParams);

        return { indexed: ids.length, errors: pageErrors + (validItems.length - ids.length) };
      };

      let queueIndex = 0;
      const numWorkers = Math.min(MAX_CONCURRENCY, pageOffsets.length);
      const PAGE_TIMEOUT_MS = 600_000;
      const INTER_PAGE_DELAY_MS = 1000;

      const workers = Array.from({ length: numWorkers }, async () => {
        while (true) {
          if (signal?.aborted) {
            logger.info("Indexer: batch reindex cancelled by client", {
              sourceType: this.config.sourceType,
              indexed,
            });
            break;
          }

          const idx = queueIndex++;
          if (idx >= pageOffsets.length) break;

          try {
            const result = await Promise.race([
              processPage(pageOffsets[idx]!),
              new Promise<never>((_, reject) =>
                setTimeout(() => reject(new Error("Page timeout (10min)")), PAGE_TIMEOUT_MS)
              ),
            ]);

            indexed += result.indexed;
            errors += result.errors;

            onProgress?.({
              current: indexed,
              total,
              percentage: Math.round((indexed / total) * 100),
            });

            if (idx < pageOffsets.length - 1) {
              await new Promise((r) => setTimeout(r, INTER_PAGE_DELAY_MS));
            }
          } catch (error) {
            logger.error("Indexer: page processing failed", {
              error: error instanceof Error ? error.message : "Unknown error",
              sourceType: this.config.sourceType,
              offset: pageOffsets[idx],
              page: idx + 1,
              totalPages: pageOffsets.length,
            });
            errors += PAGE_SIZE;
          }
        }
      });

      await Promise.all(workers);
    } catch (error) {
      logger.error("Indexer: batch reindex failed", {
        error: error instanceof Error ? error.message : "Unknown error",
        sourceType: this.config.sourceType,
        pool: ctx.pool,
        indexed,
        errors,
      });
    }

    await this.recreateHnswIndexes();

    const durationMs = Date.now() - startTime;

    logger.info("Indexer: batch reindex completed", {
      sourceType: this.config.sourceType,
      pool: ctx.pool,
      indexed,
      errors,
      total,
      durationMs,
    });

    return { sourceType: this.config.sourceType, pool: ctx.pool, indexed, errors, total, durationMs };
  }

  // ============================================
  // HELPERS
  // ============================================

  protected sanitizeData(data: Record<string, unknown>): Record<string, unknown> {
    if (this.config.excludeFields.length === 0) return data;

    const sanitized = { ...data };
    for (const field of this.config.excludeFields) {
      delete sanitized[field];
    }
    return sanitized;
  }

  protected formatKeyValue(pairs: Array<[string, unknown]>): string {
    return pairs
      .filter(([, value]) => value !== null && value !== undefined && value !== "")
      .map(([key, value]) => `${key}: ${value}`)
      .join("\n");
  }
}
