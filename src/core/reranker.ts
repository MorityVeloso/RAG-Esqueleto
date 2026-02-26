/**
 * Reranker Service - Voyage AI Rerank
 *
 * Serviço de reranking usando Voyage AI para melhorar relevância.
 * Modelo: rerank-2, latência ~300ms, melhoria +15-25% na qualidade.
 */

import { logger } from "../lib/logger";

// ============================================
// TYPES
// ============================================

export interface RerankConfig {
  model?: VoyageRerankModel;
  topK?: number;
  returnDocuments?: boolean;
}

export type VoyageRerankModel = "rerank-2" | "rerank-2-lite";

export interface RerankDocument {
  content: string;
  metadata?: Record<string, unknown>;
}

export interface RerankResult {
  index: number;
  relevanceScore: number;
  document?: RerankDocument;
}

export interface RerankResponse {
  results: RerankResult[];
  model: string;
  usage: { totalTokens: number };
  latencyMs: number;
}

interface VoyageRerankAPIResponse {
  object: string;
  data: Array<{ index: number; relevance_score: number; document?: string }>;
  model: string;
  usage: { total_tokens: number };
}

// ============================================
// CONSTANTS
// ============================================

const VOYAGE_RERANK_URL = "https://api.voyageai.com/v1/rerank";
const DEFAULT_MODEL: VoyageRerankModel = "rerank-2";
const DEFAULT_TOP_K = 10;
const MAX_DOCUMENTS = 1000;
const MAX_RETRIES = 3;
const RETRY_DELAY_MS = 1000;

// ============================================
// RERANKER SERVICE
// ============================================

export class RerankerService {
  private apiKey: string;
  private defaultConfig: Required<RerankConfig>;

  constructor(config: RerankConfig = {}) {
    const apiKey = process.env.VOYAGE_API_KEY;
    if (!apiKey) throw new Error("VOYAGE_API_KEY environment variable not configured");
    this.apiKey = apiKey;
    this.defaultConfig = {
      model: config.model ?? DEFAULT_MODEL,
      topK: config.topK ?? DEFAULT_TOP_K,
      returnDocuments: config.returnDocuments ?? false,
    };
  }

  async rerank(
    query: string,
    documents: RerankDocument[],
    config?: RerankConfig
  ): Promise<RerankResponse> {
    const startTime = Date.now();
    const mergedConfig = { ...this.defaultConfig, ...config };

    if (documents.length === 0) {
      return { results: [], model: mergedConfig.model, usage: { totalTokens: 0 }, latencyMs: 0 };
    }

    const docsToRerank = documents.slice(0, MAX_DOCUMENTS);

    if (documents.length > MAX_DOCUMENTS) {
      logger.warn("Rerank truncated documents", { original: documents.length, truncated: MAX_DOCUMENTS });
    }

    try {
      const response = await this.callRerankAPI(query, docsToRerank, mergedConfig);
      const latencyMs = Date.now() - startTime;

      logger.info("Rerank completed", {
        query: query.slice(0, 50),
        documentsCount: docsToRerank.length,
        topK: mergedConfig.topK,
        latencyMs,
      });

      return { ...response, latencyMs };
    } catch (error) {
      logger.error("Rerank failed", {
        error: error instanceof Error ? error.message : "Unknown error",
        query: query.slice(0, 50),
        documentsCount: documents.length,
      });
      throw error;
    }
  }

  async rerankTopK(
    query: string,
    documents: RerankDocument[],
    topK: number = this.defaultConfig.topK
  ): Promise<RerankDocument[]> {
    const response = await this.rerank(query, documents, { topK, returnDocuments: true });
    return response.results.slice(0, topK).map((result) => documents[result.index]!);
  }

  private async callRerankAPI(
    query: string,
    documents: RerankDocument[],
    config: Required<RerankConfig>
  ): Promise<Omit<RerankResponse, "latencyMs">> {
    let lastError: Error | null = null;

    for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
      try {
        const response = await fetch(VOYAGE_RERANK_URL, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${this.apiKey}`,
          },
          body: JSON.stringify({
            query,
            documents: documents.map((d) => d.content),
            model: config.model,
            top_k: config.topK,
            return_documents: config.returnDocuments,
          }),
        });

        if (!response.ok) {
          const errorText = await response.text();

          if (response.status === 429) {
            const retryAfter = response.headers.get("Retry-After");
            const waitMs = retryAfter ? parseInt(retryAfter, 10) * 1000 : RETRY_DELAY_MS * attempt;
            logger.warn("Voyage Rerank rate limited, retrying", { attempt, waitMs });
            await this.sleep(waitMs);
            continue;
          }

          throw new Error(`Voyage Rerank API error ${response.status}: ${errorText}`);
        }

        const data: VoyageRerankAPIResponse = await response.json();

        return {
          results: data.data.map((item) => ({
            index: item.index,
            relevanceScore: item.relevance_score,
            document: item.document
              ? { content: item.document, metadata: documents[item.index]?.metadata }
              : undefined,
          })),
          model: data.model,
          usage: { totalTokens: data.usage.total_tokens },
        };
      } catch (error) {
        lastError = error instanceof Error ? error : new Error("Unknown error");
        logger.warn("Voyage Rerank API call failed, retrying", { attempt, error: lastError.message });
        if (attempt < MAX_RETRIES) await this.sleep(RETRY_DELAY_MS * attempt);
      }
    }

    throw lastError ?? new Error("Voyage Rerank API call failed");
  }

  private sleep(ms: number): Promise<void> {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  filterByScore(results: RerankResult[], minScore: number): RerankResult[] {
    return results.filter((r) => r.relevanceScore >= minScore);
  }
}

// ============================================
// SINGLETON
// ============================================

let rerankerInstance: RerankerService | null = null;

export function getRerankerService(config?: RerankConfig): RerankerService {
  if (!rerankerInstance) {
    rerankerInstance = new RerankerService(config);
  }
  return rerankerInstance;
}

export function createRerankerService(config?: RerankConfig): RerankerService {
  return new RerankerService(config);
}
