/**
 * Indexer Registry
 *
 * Registro central de indexers.
 * Resolva indexer por sourceType e execute operações em batch.
 *
 * Uso:
 * 1. Crie um indexer concreto estendendo BaseIndexer
 * 2. Registre: getIndexerRegistry().register(myIndexer)
 * 3. Indexe: getIndexerRegistry().index("project", id, ctx)
 */

import { logger } from "../lib/logger";

import type { BaseIndexer } from "./base-indexer";
import type { IndexerContext, IndexResult, BatchResult, ProgressCallback } from "./types";
import type { AiEmbeddingSourceType } from "../types/ai";

class IndexerRegistry {
  private indexers = new Map<string, BaseIndexer>();

  register(indexer: BaseIndexer): void {
    const sourceType = indexer.sourceType;
    if (this.indexers.has(sourceType)) {
      logger.warn("IndexerRegistry: overwriting existing indexer", { sourceType });
    }
    this.indexers.set(sourceType, indexer);
  }

  get(sourceType: AiEmbeddingSourceType): BaseIndexer | undefined {
    return this.indexers.get(sourceType);
  }

  has(sourceType: string): boolean {
    return this.indexers.has(sourceType);
  }

  getRegisteredTypes(): string[] {
    return Array.from(this.indexers.keys());
  }

  getTypesByPool(pool: "tenant" | "shared"): string[] {
    return Array.from(this.indexers.entries())
      .filter(([, indexer]) => indexer.pool === pool)
      .map(([type]) => type);
  }

  async index(
    sourceType: AiEmbeddingSourceType,
    id: string | number,
    ctx: IndexerContext
  ): Promise<IndexResult | null> {
    const indexer = this.indexers.get(sourceType);
    if (!indexer) {
      logger.warn("IndexerRegistry: no indexer registered", { sourceType });
      return null;
    }
    return indexer.index(id, ctx);
  }

  async reindexAll(
    sourceType: AiEmbeddingSourceType,
    ctx: IndexerContext,
    onProgress?: ProgressCallback,
    signal?: AbortSignal
  ): Promise<BatchResult | null> {
    const indexer = this.indexers.get(sourceType);
    if (!indexer) {
      logger.warn("IndexerRegistry: no indexer registered for reindexAll", { sourceType });
      return null;
    }
    return indexer.indexAll(ctx, onProgress, signal);
  }

  async delete(
    sourceType: AiEmbeddingSourceType,
    id: string | number,
    ctx: IndexerContext
  ) {
    const indexer = this.indexers.get(sourceType);
    if (!indexer) {
      logger.warn("IndexerRegistry: no indexer registered for delete", { sourceType });
      return null;
    }
    return indexer.delete(id, ctx);
  }
}

// ============================================
// SINGLETON
// ============================================

let registryInstance: IndexerRegistry | null = null;

export function getIndexerRegistry(): IndexerRegistry {
  if (!registryInstance) {
    registryInstance = new IndexerRegistry();
  }
  return registryInstance;
}

/**
 * Inicializa o registry com indexers personalizados.
 *
 * @example
 * import { getIndexerRegistry } from "./registry";
 * import { MyProjectIndexer } from "./my-project-indexer";
 *
 * await initializeRegistry([
 *   new MyProjectIndexer(),
 *   new MyDocumentIndexer(),
 * ]);
 */
export async function initializeRegistry(
  indexers: BaseIndexer[]
): Promise<IndexerRegistry> {
  const registry = getIndexerRegistry();

  for (const indexer of indexers) {
    registry.register(indexer);
  }

  logger.info("IndexerRegistry initialized", {
    registeredTypes: registry.getRegisteredTypes(),
  });

  return registry;
}
