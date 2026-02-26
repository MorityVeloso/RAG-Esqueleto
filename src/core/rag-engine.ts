/**
 * RAG Engine - Retrieval Augmented Generation
 *
 * Orquestra o pipeline completo de RAG:
 * 1. Retrieval: Busca documentos relevantes (hybrid)
 * 2. Augmentation: Monta contexto para o LLM
 * 3. Generation: Gera resposta com o contexto
 */

import { logger } from "../lib/logger";

import { BM25Index } from "./bm25-index";
import {
  getCachedRAGResponse,
  setCachedRAGResponse,
  invalidateRAGResponseCache,
} from "./context-cache";
import {
  getDocumentProcessor,
  type DocumentProcessor,
} from "./document-processor";
import {
  getEmbeddingsService,
  type EmbeddingsService,
} from "./embeddings";
import {
  getHybridRetriever,
  type HybridRetriever,
  type HybridSearchResult,
} from "./hybrid-retriever";
import {
  getVectorStore,
  type VectorStore,
  type UpsertEmbeddingParams,
} from "./vector-store";

import type { AiEmbeddingSourceType } from "../types/ai";

// ============================================
// TYPES
// ============================================

export interface RAGConfig {
  maxContextTokens?: number;
  maxRetrievedDocs?: number;
  minRelevanceScore?: number;
  includeSourceReferences?: boolean;
}

export interface RAGContext {
  documents: RAGContextDocument[];
  totalTokens: number;
  retrievalLatencyMs: number;
  cached?: boolean;
}

export interface RAGContextDocument {
  id: string;
  content: string;
  sourceType: string;
  sourceId: string | null;
  relevanceScore: number;
  metadata?: Record<string, unknown>;
}

export interface IndexDocumentParams {
  content: string;
  sourceType: AiEmbeddingSourceType;
  sourceId: string;
  organizationId: number | null;
  metadata?: Record<string, unknown>;
}

export interface RAGResponse {
  context: RAGContext;
  prompt: string;
  systemPrompt: string;
}

// ============================================
// CONSTANTS
// ============================================

const DEFAULT_MAX_CONTEXT_TOKENS = 8000;
const DEFAULT_MAX_RETRIEVED_DOCS = 10;
const DEFAULT_MIN_RELEVANCE_SCORE = 0.5;

// ============================================
// RAG ENGINE
// ============================================

export class RAGEngine {
  private retriever: HybridRetriever;
  private vectorStore: VectorStore;
  private embeddings: EmbeddingsService;
  private documentProcessor: DocumentProcessor;
  private bm25Index: BM25Index;
  private config: Required<RAGConfig>;

  constructor(config: RAGConfig = {}) {
    this.bm25Index = new BM25Index();
    this.retriever = getHybridRetriever({}, this.bm25Index);
    this.vectorStore = getVectorStore();
    this.embeddings = getEmbeddingsService();
    this.documentProcessor = getDocumentProcessor();

    this.config = {
      maxContextTokens: config.maxContextTokens ?? DEFAULT_MAX_CONTEXT_TOKENS,
      maxRetrievedDocs: config.maxRetrievedDocs ?? DEFAULT_MAX_RETRIEVED_DOCS,
      minRelevanceScore: config.minRelevanceScore ?? DEFAULT_MIN_RELEVANCE_SCORE,
      includeSourceReferences: config.includeSourceReferences ?? true,
    };
  }

  async retrieve(
    query: string,
    organizationId: number,
    skipCache = false
  ): Promise<RAGContext> {
    const startTime = Date.now();

    if (!skipCache) {
      const cached = await getCachedRAGResponse<RAGContext>(organizationId, query);
      if (cached.data) {
        logger.debug("RAG context cache hit", { organizationId });
        return { ...cached.data, cached: true, retrievalLatencyMs: Date.now() - startTime };
      }
    }

    try {
      const searchResponse = await this.retriever.search(query, organizationId, {
        limit: this.config.maxRetrievedDocs,
        threshold: this.config.minRelevanceScore,
      });

      const relevantDocs = searchResponse.results.filter(
        (doc) => (doc.scores.rerank ?? doc.scores.rrf) >= this.config.minRelevanceScore
      );

      const { documents, totalTokens } = this.truncateToTokenLimit(relevantDocs);

      const latencyMs = Date.now() - startTime;

      const context: RAGContext = {
        documents,
        totalTokens,
        retrievalLatencyMs: latencyMs,
        cached: false,
      };

      await setCachedRAGResponse(organizationId, query, context);

      logger.info("RAG context retrieved", {
        organizationId,
        docsFound: searchResponse.results.length,
        docsUsed: documents.length,
        totalTokens,
        latencyMs,
      });

      return context;
    } catch (error) {
      logger.error("RAG retrieve failed", {
        error: error instanceof Error ? error.message : "Unknown error",
        organizationId,
      });
      throw error;
    }
  }

  async prepare(
    query: string,
    organizationId: number,
    systemPromptTemplate?: string
  ): Promise<RAGResponse> {
    const context = await this.retrieve(query, organizationId);
    const contextText = this.formatContextForPrompt(context.documents);
    const systemPrompt = this.buildSystemPrompt(systemPromptTemplate, contextText);

    return { context, prompt: query, systemPrompt };
  }

  async indexDocument(params: IndexDocumentParams): Promise<string[]> {
    const startTime = Date.now();

    try {
      const processed = this.documentProcessor.process(
        params.content,
        params.sourceType,
        params.sourceId,
        params.metadata
      );

      const contents = processed.chunks.map((c) => c.content);
      const { embeddings } = await this.embeddings.embedBatch(contents);

      const upsertParams: UpsertEmbeddingParams[] = processed.chunks.map((chunk, i) => ({
        organizationId: params.organizationId,
        sourceType: params.sourceType,
        sourceId: params.sourceId,
        content: chunk.content,
        embedding: embeddings[i]!,
        chunkIndex: chunk.index,
        metadata: chunk.metadata,
      }));

      const ids = await this.vectorStore.batchUpsert(upsertParams);

      for (const chunk of processed.chunks) {
        this.bm25Index.addDocument({
          id: `${params.sourceId}-${chunk.index}`,
          content: chunk.content,
          metadata: chunk.metadata,
        });
      }

      if (params.organizationId !== null) {
        await invalidateRAGResponseCache(params.organizationId);
      }

      const latencyMs = Date.now() - startTime;

      logger.info("Document indexed", {
        sourceType: params.sourceType,
        sourceId: params.sourceId,
        chunksCount: processed.chunks.length,
        latencyMs,
      });

      return ids;
    } catch (error) {
      logger.error("Index document failed", {
        error: error instanceof Error ? error.message : "Unknown error",
        sourceType: params.sourceType,
        sourceId: params.sourceId,
      });
      throw error;
    }
  }

  async indexDocuments(documents: IndexDocumentParams[]): Promise<string[][]> {
    const results: string[][] = [];
    for (const doc of documents) {
      results.push(await this.indexDocument(doc));
    }
    return results;
  }

  async removeDocument(
    organizationId: number | null,
    sourceType: AiEmbeddingSourceType,
    sourceId: string
  ): Promise<number> {
    const deletedCount = await this.vectorStore.deleteBySource(organizationId, sourceType, sourceId);

    this.removeBM25DocumentsBySource(sourceId);

    if (organizationId !== null) {
      await invalidateRAGResponseCache(organizationId);
    }

    logger.info("Document removed from index", { organizationId, sourceType, sourceId, deletedCount });

    return deletedCount;
  }

  private removeBM25DocumentsBySource(sourceId: string): number {
    let removed = 0;
    let chunkIndex = 0;

    while (chunkIndex < 1000) {
      const docId = `${sourceId}-${chunkIndex}`;
      const wasRemoved = this.bm25Index.removeDocument(docId);
      if (wasRemoved) {
        removed++;
        chunkIndex++;
      } else {
        break;
      }
    }

    if (removed > 0) logger.debug("BM25 documents removed", { sourceId, removed });

    return removed;
  }

  private truncateToTokenLimit(
    docs: HybridSearchResult[]
  ): { documents: RAGContextDocument[]; totalTokens: number } {
    const documents: RAGContextDocument[] = [];
    let totalTokens = 0;

    for (const doc of docs) {
      const docTokens = this.estimateTokens(doc.content);

      if (totalTokens + docTokens > this.config.maxContextTokens) {
        const remainingTokens = this.config.maxContextTokens - totalTokens;
        if (remainingTokens > 100) {
          const truncatedContent = this.truncateContent(doc.content, remainingTokens);
          documents.push({
            id: doc.id,
            content: truncatedContent,
            sourceType: doc.sourceType ?? "unknown",
            sourceId: doc.sourceId ?? null,
            relevanceScore: doc.scores.rerank ?? doc.scores.rrf,
            metadata: doc.metadata,
          });
          totalTokens += this.estimateTokens(truncatedContent);
        }
        break;
      }

      documents.push({
        id: doc.id,
        content: doc.content,
        sourceType: doc.sourceType ?? "unknown",
        sourceId: doc.sourceId ?? null,
        relevanceScore: doc.scores.rerank ?? doc.scores.rrf,
        metadata: doc.metadata,
      });
      totalTokens += docTokens;
    }

    return { documents, totalTokens };
  }

  private formatContextForPrompt(documents: RAGContextDocument[]): string {
    if (documents.length === 0) return "";

    const formatted = documents
      .map((doc, i) => {
        const source = this.config.includeSourceReferences
          ? ` [Fonte: ${doc.sourceType}/${doc.sourceId}]`
          : "";
        return `[${i + 1}]${source}\n${doc.content}`;
      })
      .join("\n\n---\n\n");

    return `CONTEXTO RELEVANTE:\n\n${formatted}`;
  }

  private buildSystemPrompt(template: string | undefined, contextText: string): string {
    const basePrompt =
      template ??
      `Você é um assistente especializado.
Use o contexto fornecido para responder às perguntas do usuário.
Se a informação não estiver no contexto, diga que não tem informação suficiente.
Sempre cite as fontes quando usar informações do contexto.`;

    if (!contextText) return basePrompt;
    return `${basePrompt}\n\n${contextText}`;
  }

  private estimateTokens(text: string): number {
    return Math.ceil(text.length / 3.5);
  }

  private truncateContent(content: string, maxTokens: number): string {
    const maxChars = maxTokens * 3.5;
    if (content.length <= maxChars) return content;
    return content.slice(0, maxChars - 3) + "...";
  }

  getBM25Index(): BM25Index {
    return this.bm25Index;
  }

  async getStats(organizationId: number): Promise<{
    vectorStoreStats: { totalEmbeddings: number; bySourceType: Record<string, number> };
    bm25Stats: { totalDocuments: number; totalTerms: number };
  }> {
    const vectorStoreStats = await this.vectorStore.getStats(organizationId);
    const bm25Stats = this.bm25Index.getStats();

    return {
      vectorStoreStats,
      bm25Stats: {
        totalDocuments: bm25Stats.totalDocuments,
        totalTerms: bm25Stats.totalTerms,
      },
    };
  }
}

// ============================================
// SINGLETON
// ============================================

let ragEngineInstance: RAGEngine | null = null;

export function getRAGEngine(config?: RAGConfig): RAGEngine {
  if (!ragEngineInstance) {
    ragEngineInstance = new RAGEngine(config);
  }
  return ragEngineInstance;
}

export function createRAGEngine(config?: RAGConfig): RAGEngine {
  return new RAGEngine(config);
}
