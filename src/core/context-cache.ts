/**
 * RAG Context Cache
 *
 * Redis caching for embeddings and RAG responses.
 * Extracted from the original context-cache.ts — domain-specific functions removed.
 *
 * TTLs:
 * - Embeddings: 20 days (stable, expensive to regenerate)
 * - RAG responses: 1 hour (per-org, per-query)
 */

import { logger } from "../lib/logger";
import { cache, isRedisAvailable } from "../lib/redis";

const CACHE_TTL = {
  EMBEDDING: 60 * 60 * 24 * 20, // 20 days
  RAG_RESPONSE: 60 * 60,          // 1 hour
};

const CACHE_PREFIX = {
  EMBEDDING: "ai:embed:",
  RAG_RESPONSE: "ai:rag:",
};

export interface CacheResult<T> {
  data: T | null;
  cached: boolean;
  cacheKey?: string;
}

// ============================================
// HASH HELPERS
// ============================================

/** FNV-1a hash for stable cache keys */
function fnv1a(text: string): string {
  let hash = 2166136261;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(16);
}

function generateEmbeddingKey(text: string): string {
  return `${CACHE_PREFIX.EMBEDDING}${fnv1a(text)}`;
}

function generateRAGResponseKey(organizationId: number, queryHash: string): string {
  return `${CACHE_PREFIX.RAG_RESPONSE}${organizationId}:${queryHash}`;
}

export function hashQuery(query: string): string {
  return fnv1a(query.toLowerCase().trim());
}

// ============================================
// EMBEDDING CACHE
// ============================================

export async function getCachedEmbedding(
  text: string
): Promise<CacheResult<number[]>> {
  const available = await isRedisAvailable();
  if (!available) return { data: null, cached: false };

  const cacheKey = generateEmbeddingKey(text);

  try {
    const cached = await cache.get<number[]>(cacheKey);
    if (cached) {
      logger.debug("Embedding cache hit", { keyPrefix: cacheKey.slice(0, 20) });
      return { data: cached, cached: true, cacheKey };
    }
    return { data: null, cached: false, cacheKey };
  } catch (error) {
    logger.error("Embedding cache get error", {
      error: error instanceof Error ? error.message : "Unknown error",
    });
    return { data: null, cached: false, cacheKey };
  }
}

export async function setCachedEmbedding(
  text: string,
  embedding: number[]
): Promise<boolean> {
  const available = await isRedisAvailable();
  if (!available) return false;

  const cacheKey = generateEmbeddingKey(text);

  try {
    await cache.set(cacheKey, embedding, { ttl: CACHE_TTL.EMBEDDING });
    logger.debug("Embedding cached", {
      keyPrefix: cacheKey.slice(0, 20),
      dimensions: embedding.length,
    });
    return true;
  } catch (error) {
    logger.error("Embedding cache set error", {
      error: error instanceof Error ? error.message : "Unknown error",
    });
    return false;
  }
}

// ============================================
// RAG RESPONSE CACHE
// ============================================

export async function getCachedRAGResponse<T>(
  organizationId: number,
  query: string
): Promise<CacheResult<T>> {
  const available = await isRedisAvailable();
  if (!available) return { data: null, cached: false };

  const queryHash = hashQuery(query);
  const cacheKey = generateRAGResponseKey(organizationId, queryHash);

  try {
    const cached = await cache.get<T>(cacheKey);
    if (cached) {
      logger.debug("RAG response cache hit", { organizationId, queryHash });
      return { data: cached, cached: true, cacheKey };
    }
    return { data: null, cached: false, cacheKey };
  } catch (error) {
    logger.error("RAG response cache get error", {
      error: error instanceof Error ? error.message : "Unknown error",
    });
    return { data: null, cached: false, cacheKey };
  }
}

export async function setCachedRAGResponse<T>(
  organizationId: number,
  query: string,
  response: T
): Promise<boolean> {
  const available = await isRedisAvailable();
  if (!available) return false;

  const queryHash = hashQuery(query);
  const cacheKey = generateRAGResponseKey(organizationId, queryHash);

  try {
    await cache.set(cacheKey, response, { ttl: CACHE_TTL.RAG_RESPONSE });
    logger.debug("RAG response cached", { organizationId, queryHash });
    return true;
  } catch (error) {
    logger.error("RAG response cache set error", {
      error: error instanceof Error ? error.message : "Unknown error",
    });
    return false;
  }
}

export async function invalidateRAGResponseCache(
  organizationId: number
): Promise<number> {
  const available = await isRedisAvailable();
  if (!available) return 0;

  try {
    const count = await cache.invalidatePattern(
      `${CACHE_PREFIX.RAG_RESPONSE}${organizationId}:*`
    );
    logger.info("RAG response cache invalidated", { organizationId, count });
    return count;
  } catch (error) {
    logger.error("Failed to invalidate RAG response cache", {
      error: error instanceof Error ? error.message : "Unknown error",
      organizationId,
    });
    return 0;
  }
}
