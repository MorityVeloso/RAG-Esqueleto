/**
 * Hybrid Retriever - Dense + BM25 + RRF
 *
 * Combina busca vetorial (dense) com BM25 (sparse) usando
 * Reciprocal Rank Fusion para melhor relevância.
 *
 * Score RRF = sum(weight / (k + rank + 1))
 * Opcionalmente aplica reranking Voyage AI para +15-25% qualidade.
 */

import { isFeatureEnabled } from "../lib/feature-flags";
import { logger } from "../lib/logger";

import { type BM25Index, type BM25SearchResult } from "./bm25-index";
import { getEmbeddingsService, type EmbeddingsService } from "./embeddings";
import { getRerankerService, type RerankerService } from "./reranker";
import { getVectorStore, type VectorStore, type SearchOptions } from "./vector-store";

import type { VectorSearchResult } from "../types/ai";

// ============================================
// TYPES
// ============================================

export interface HybridRetrieverConfig {
  denseWeight?: number;
  sparseWeight?: number;
  rrfK?: number;
  useReranking?: boolean;
  rerankTopK?: number;
}

export interface HybridSearchOptions extends SearchOptions {
  useDense?: boolean;
  useSparse?: boolean;
  includeShared?: boolean;
}

export interface HybridSearchResult {
  id: string;
  content: string;
  sourceType?: string;
  sourceId?: string | null;
  metadata?: Record<string, unknown>;
  scores: {
    dense?: number;
    sparse?: number;
    rrf: number;
    rerank?: number;
  };
}

export interface HybridSearchResponse {
  results: HybridSearchResult[];
  latencyMs: number;
  denseCount: number;
  sparseCount: number;
  reranked: boolean;
}

// ============================================
// CONSTANTS
// ============================================

const DEFAULT_DENSE_WEIGHT = 0.5;
const DEFAULT_SPARSE_WEIGHT = 0.5;
const DEFAULT_RRF_K = 60;
const DEFAULT_RERANK_TOP_K = 20;

// ============================================
// HYBRID RETRIEVER
// ============================================

export class HybridRetriever {
  private vectorStore: VectorStore;
  private embeddingsService: EmbeddingsService;
  private reranker: RerankerService;
  private bm25Index: BM25Index | null = null;
  private config: Required<HybridRetrieverConfig>;

  constructor(config: HybridRetrieverConfig = {}, bm25Index?: BM25Index) {
    this.vectorStore = getVectorStore();
    this.embeddingsService = getEmbeddingsService();
    this.reranker = getRerankerService();
    this.bm25Index = bm25Index ?? null;

    this.config = {
      denseWeight: config.denseWeight ?? DEFAULT_DENSE_WEIGHT,
      sparseWeight: config.sparseWeight ?? DEFAULT_SPARSE_WEIGHT,
      rrfK: config.rrfK ?? DEFAULT_RRF_K,
      useReranking: config.useReranking ?? true,
      rerankTopK: config.rerankTopK ?? DEFAULT_RERANK_TOP_K,
    };
  }

  setBM25Index(index: BM25Index): void {
    this.bm25Index = index;
  }

  async search(
    query: string,
    organizationId: number,
    options: HybridSearchOptions = {}
  ): Promise<HybridSearchResponse> {
    const startTime = Date.now();
    const limit = options.limit ?? 10;
    const useDense = options.useDense ?? true;
    const useSparse = options.useSparse ?? this.bm25Index !== null;

    const sharedEnabled = await isFeatureEnabled("AI_SHARED_SEARCH_ENABLED");
    const includeShared = (options.includeShared ?? true) && sharedEnabled;

    let denseResults: VectorSearchResult[] = [];
    let sparseResults: BM25SearchResult[] = [];

    const searches: Promise<void>[] = [];

    if (useDense) {
      searches.push(
        this.denseSearch(query, organizationId, { ...options, includeShared }).then((r) => {
          denseResults = r;
        })
      );
    }

    if (useSparse && this.bm25Index) {
      searches.push(
        Promise.resolve().then(() => {
          sparseResults = this.bm25Index!.search(query, limit * 2);
        })
      );
    }

    await Promise.all(searches);

    const fusedResults = this.reciprocalRankFusion(denseResults, sparseResults, limit * 2);

    let finalResults = fusedResults;
    let reranked = false;

    if (this.config.useReranking && fusedResults.length > 0) {
      try {
        finalResults = await this.applyReranking(query, fusedResults);
        reranked = true;
      } catch (error) {
        logger.warn("Reranking failed, using RRF results", {
          error: error instanceof Error ? error.message : "Unknown",
        });
      }
    }

    const results = finalResults.slice(0, limit);
    const latencyMs = Date.now() - startTime;

    logger.info("Hybrid search completed", {
      organizationId,
      denseCount: denseResults.length,
      sparseCount: sparseResults.length,
      fusedCount: fusedResults.length,
      finalCount: results.length,
      reranked,
      latencyMs,
    });

    return { results, latencyMs, denseCount: denseResults.length, sparseCount: sparseResults.length, reranked };
  }

  private async denseSearch(
    query: string,
    organizationId: number,
    options: SearchOptions & { includeShared?: boolean }
  ): Promise<VectorSearchResult[]> {
    const { embedding } = await this.embeddingsService.embedQuery(query);
    const searchLimit = (options.limit ?? 10) * 2;

    if (options.includeShared) {
      return this.vectorStore.searchHybrid(embedding, organizationId, {
        ...options,
        limit: searchLimit,
        includeShared: true,
      });
    }

    return this.vectorStore.search(embedding, organizationId, { ...options, limit: searchLimit });
  }

  private reciprocalRankFusion(
    denseResults: VectorSearchResult[],
    sparseResults: BM25SearchResult[],
    limit: number
  ): HybridSearchResult[] {
    const k = this.config.rrfK;
    const scores = new Map<string, HybridSearchResult>();

    denseResults.forEach((result, rank) => {
      const rrfScore = this.config.denseWeight / (k + rank + 1);
      const existing = scores.get(result.id);

      if (existing) {
        existing.scores.dense = result.similarity;
        existing.scores.rrf += rrfScore;
      } else {
        scores.set(result.id, {
          id: result.id,
          content: result.content,
          sourceType: result.sourceType,
          sourceId: result.sourceId,
          metadata: result.metadata,
          scores: { dense: result.similarity, rrf: rrfScore },
        });
      }
    });

    sparseResults.forEach((result, rank) => {
      const rrfScore = this.config.sparseWeight / (k + rank + 1);
      const existing = scores.get(result.id);

      if (existing) {
        existing.scores.sparse = result.score;
        existing.scores.rrf += rrfScore;
      } else {
        scores.set(result.id, {
          id: result.id,
          content: result.content,
          metadata: result.metadata,
          scores: { sparse: result.score, rrf: rrfScore },
        });
      }
    });

    return Array.from(scores.values())
      .sort((a, b) => b.scores.rrf - a.scores.rrf)
      .slice(0, limit);
  }

  private async applyReranking(
    query: string,
    results: HybridSearchResult[]
  ): Promise<HybridSearchResult[]> {
    const topK = Math.min(this.config.rerankTopK, results.length);
    const toRerank = results.slice(0, topK);

    const rerankResponse = await this.reranker.rerank(
      query,
      toRerank.map((r) => ({ content: r.content, metadata: r.metadata })),
      { topK }
    );

    const rerankedResults: HybridSearchResult[] = rerankResponse.results.map((r) => ({
      ...toRerank[r.index]!,
      scores: { ...toRerank[r.index]!.scores, rerank: r.relevanceScore },
    }));

    const rerankedIds = new Set(rerankedResults.map((r) => r.id));
    const remaining = results.slice(topK).filter((r) => !rerankedIds.has(r.id));

    return [...rerankedResults, ...remaining];
  }

  async denseOnly(
    query: string,
    organizationId: number,
    options: SearchOptions = {}
  ): Promise<HybridSearchResponse> {
    return this.search(query, organizationId, { ...options, useDense: true, useSparse: false });
  }

  sparseOnly(query: string, limit: number = 10): BM25SearchResult[] {
    if (!this.bm25Index) throw new Error("BM25 index not configured");
    return this.bm25Index.search(query, limit);
  }
}

// ============================================
// SINGLETON
// ============================================

let hybridRetrieverInstance: HybridRetriever | null = null;

export function getHybridRetriever(
  config?: HybridRetrieverConfig,
  bm25Index?: BM25Index
): HybridRetriever {
  if (!hybridRetrieverInstance) {
    hybridRetrieverInstance = new HybridRetriever(config, bm25Index);
  }
  return hybridRetrieverInstance;
}

export function createHybridRetriever(
  config?: HybridRetrieverConfig,
  bm25Index?: BM25Index
): HybridRetriever {
  return new HybridRetriever(config, bm25Index);
}
