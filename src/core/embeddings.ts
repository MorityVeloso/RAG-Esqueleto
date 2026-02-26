/**
 * Embeddings Service - Voyage AI Client
 *
 * Cliente para geração de embeddings usando Voyage AI.
 *
 * - Modelo: voyage-3.5 (1024 dimensões)
 * - Cache Redis: 20 dias
 * - Batch até 128 textos/chamada
 * - Retry 3x com backoff
 */

import { logger } from "../lib/logger";

import { getCachedEmbedding, setCachedEmbedding } from "./context-cache";

// ============================================
// TYPES
// ============================================

export interface EmbeddingConfig {
  model?: VoyageModel;
  inputType?: VoyageInputType;
  truncation?: boolean;
  skipCache?: boolean;
}

export type VoyageModel = "voyage-3" | "voyage-3.5" | "voyage-3-lite" | "voyage-3.5-lite" | "voyage-code-3";
export type VoyageInputType = "query" | "document";

export interface EmbeddingResult {
  embedding: number[];
  model: string;
  usage: { totalTokens: number };
  latencyMs: number;
}

export interface BatchEmbeddingResult {
  embeddings: number[][];
  model: string;
  usage: { totalTokens: number };
  latencyMs: number;
}

interface VoyageResponse {
  object: string;
  data: Array<{ object: string; embedding: number[]; index: number }>;
  model: string;
  usage: { total_tokens: number };
}

// ============================================
// CONSTANTS
// ============================================

const VOYAGE_API_URL = "https://api.voyageai.com/v1/embeddings";
const DEFAULT_MODEL: VoyageModel = "voyage-3.5";
const MAX_BATCH_SIZE = 128;
const MAX_RETRIES = 3;
const RETRY_DELAY_MS = 1000;

// ============================================
// EMBEDDINGS SERVICE
// ============================================

export class EmbeddingsService {
  private apiKey: string;
  private defaultConfig: Required<EmbeddingConfig>;

  constructor(config: EmbeddingConfig = {}) {
    const apiKey = process.env.VOYAGE_API_KEY;
    if (!apiKey) throw new Error("VOYAGE_API_KEY environment variable not configured");
    this.apiKey = apiKey;
    this.defaultConfig = {
      model: config.model ?? DEFAULT_MODEL,
      inputType: config.inputType ?? "document",
      truncation: config.truncation ?? true,
      skipCache: config.skipCache ?? false,
    };
  }

  async embed(text: string, config?: EmbeddingConfig): Promise<EmbeddingResult> {
    const startTime = Date.now();

    const cached = await getCachedEmbedding(text);
    if (cached.data) {
      logger.debug("Embedding cache hit", { textLength: text.length });
      return {
        embedding: cached.data,
        model: this.defaultConfig.model,
        usage: { totalTokens: 0 },
        latencyMs: Date.now() - startTime,
      };
    }

    const result = await this.embedBatch([text], config);
    const embedding = result.embeddings[0]!;

    await setCachedEmbedding(text, embedding);

    return {
      embedding,
      model: result.model,
      usage: result.usage,
      latencyMs: result.latencyMs,
    };
  }

  async embedQuery(query: string): Promise<EmbeddingResult> {
    return this.embed(query, { inputType: "query" });
  }

  async embedBatch(texts: string[], config?: EmbeddingConfig): Promise<BatchEmbeddingResult> {
    if (texts.length === 0) {
      return { embeddings: [], model: this.defaultConfig.model, usage: { totalTokens: 0 }, latencyMs: 0 };
    }

    const startTime = Date.now();
    const mergedConfig = { ...this.defaultConfig, ...config };
    const useCache = !config?.skipCache;

    if (!useCache) {
      let totalTokens = 0;
      const allEmbeddings: number[][] = [];

      for (let i = 0; i < texts.length; i += MAX_BATCH_SIZE) {
        const batch = texts.slice(i, i + MAX_BATCH_SIZE);
        const result = await this.callVoyageAPI(batch, mergedConfig);
        allEmbeddings.push(...result.embeddings);
        totalTokens += result.usage.totalTokens;
      }

      logger.info("Batch embeddings generated (no cache)", {
        textCount: texts.length,
        model: mergedConfig.model,
        totalTokens,
        latencyMs: Date.now() - startTime,
      });

      return { embeddings: allEmbeddings, model: mergedConfig.model, usage: { totalTokens }, latencyMs: Date.now() - startTime };
    }

    const cacheResults = await Promise.all(texts.map((text) => getCachedEmbedding(text)));

    const uncachedIndices: number[] = [];
    const uncachedTexts: string[] = [];
    const cachedEmbeddings: Map<number, number[]> = new Map();

    cacheResults.forEach((result, index) => {
      if (result.data) {
        cachedEmbeddings.set(index, result.data);
      } else {
        uncachedIndices.push(index);
        uncachedTexts.push(texts[index]!);
      }
    });

    let totalTokens = 0;
    const newEmbeddings: number[][] = [];

    if (uncachedTexts.length > 0) {
      for (let i = 0; i < uncachedTexts.length; i += MAX_BATCH_SIZE) {
        const batch = uncachedTexts.slice(i, i + MAX_BATCH_SIZE);
        const result = await this.callVoyageAPI(batch, mergedConfig);
        newEmbeddings.push(...result.embeddings);
        totalTokens += result.usage.totalTokens;
      }

      await Promise.all(
        uncachedTexts.map((text, i) => setCachedEmbedding(text, newEmbeddings[i]!))
      );
    }

    const allEmbeddings: number[][] = new Array(texts.length);
    let newEmbeddingIndex = 0;

    for (let i = 0; i < texts.length; i++) {
      const cached = cachedEmbeddings.get(i);
      if (cached) {
        allEmbeddings[i] = cached;
      } else {
        allEmbeddings[i] = newEmbeddings[newEmbeddingIndex]!;
        newEmbeddingIndex++;
      }
    }

    const latencyMs = Date.now() - startTime;

    logger.info("Batch embeddings generated", {
      textCount: texts.length,
      cachedCount: cachedEmbeddings.size,
      generatedCount: uncachedTexts.length,
      model: mergedConfig.model,
      totalTokens,
      latencyMs,
    });

    return { embeddings: allEmbeddings, model: mergedConfig.model, usage: { totalTokens }, latencyMs };
  }

  private async callVoyageAPI(
    texts: string[],
    config: Required<EmbeddingConfig>
  ): Promise<BatchEmbeddingResult> {
    let lastError: Error | null = null;

    for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
      try {
        const startTime = Date.now();

        const response = await fetch(VOYAGE_API_URL, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${this.apiKey}`,
          },
          body: JSON.stringify({
            input: texts,
            model: config.model,
            input_type: config.inputType,
            truncation: config.truncation,
          }),
          signal: AbortSignal.timeout(30_000),
        });

        if (!response.ok) {
          const errorText = await response.text();

          if (response.status === 429) {
            const retryAfter = response.headers.get("Retry-After");
            const waitMs = retryAfter ? parseInt(retryAfter, 10) * 1000 : RETRY_DELAY_MS * attempt;
            logger.warn("Voyage AI rate limited, retrying", { attempt, waitMs });
            await this.sleep(waitMs);
            continue;
          }

          throw new Error(`Voyage API error ${response.status}: ${errorText}`);
        }

        const data: VoyageResponse = await response.json();
        const latencyMs = Date.now() - startTime;
        const sortedData = data.data.sort((a, b) => a.index - b.index);

        return {
          embeddings: sortedData.map((d) => d.embedding),
          model: data.model,
          usage: { totalTokens: data.usage.total_tokens },
          latencyMs,
        };
      } catch (error) {
        lastError = error instanceof Error ? error : new Error("Unknown error");
        logger.warn("Voyage API call failed, retrying", { attempt, error: lastError.message });
        if (attempt < MAX_RETRIES) await this.sleep(RETRY_DELAY_MS * attempt);
      }
    }

    logger.error("Voyage API call failed after retries", { maxRetries: MAX_RETRIES, error: lastError?.message });
    throw lastError ?? new Error("Voyage API call failed");
  }

  private sleep(ms: number): Promise<void> {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  estimateTokens(text: string): number {
    return Math.ceil(text.length / 4);
  }

  estimateBatchTokens(texts: string[]): number {
    return texts.reduce((sum, text) => sum + this.estimateTokens(text), 0);
  }
}

// ============================================
// SINGLETON
// ============================================

let embeddingsInstance: EmbeddingsService | null = null;

export function getEmbeddingsService(config?: EmbeddingConfig): EmbeddingsService {
  if (!embeddingsInstance) {
    embeddingsInstance = new EmbeddingsService(config);
  }
  return embeddingsInstance;
}

export function createEmbeddingsService(config?: EmbeddingConfig): EmbeddingsService {
  return new EmbeddingsService(config);
}
