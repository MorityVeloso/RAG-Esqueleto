/**
 * RAG-Esqueleto - Public API
 *
 * Standalone RAG engine: Hybrid Dense+BM25+RRF+Voyage Rerank on pgvector.
 *
 * Quick start:
 * ```ts
 * import { getRAGEngine } from "rag-esqueleto";
 *
 * const rag = getRAGEngine();
 *
 * // Index a document
 * await rag.indexDocument({
 *   content: "Conteúdo do documento...",
 *   sourceType: "document",
 *   sourceId: "doc-123",
 *   organizationId: 1,
 * });
 *
 * // Retrieve context for a query
 * const context = await rag.retrieve("qual o prazo?", 1);
 * console.log(context.documents);
 *
 * // Prepare full RAG response (context + prompts)
 * const { systemPrompt, prompt } = await rag.prepare("qual o prazo?", 1);
 * ```
 */

// ── Core ──────────────────────────────────────────────────────────────────────

export { RAGEngine, getRAGEngine, createRAGEngine } from "./core/rag-engine";
export type { RAGConfig, RAGContext, RAGContextDocument, IndexDocumentParams, RAGResponse } from "./core/rag-engine";

export { HybridRetriever, getHybridRetriever, createHybridRetriever } from "./core/hybrid-retriever";
export type { HybridRetrieverConfig, HybridSearchOptions, HybridSearchResult, HybridSearchResponse } from "./core/hybrid-retriever";

export { VectorStore, getVectorStore, createVectorStore } from "./core/vector-store";
export type { VectorStoreConfig, SearchOptions, UpsertEmbeddingParams, VectorStoreStats } from "./core/vector-store";

export { EmbeddingsService, getEmbeddingsService, createEmbeddingsService } from "./core/embeddings";
export type { EmbeddingConfig, EmbeddingResult, BatchEmbeddingResult } from "./core/embeddings";

export { RerankerService, getRerankerService, createRerankerService } from "./core/reranker";
export type { RerankConfig, RerankDocument, RerankResult, RerankResponse } from "./core/reranker";

export { BM25Index, getBM25Index, createBM25Index } from "./core/bm25-index";
export type { BM25Config, IndexedDocument, BM25SearchResult } from "./core/bm25-index";

export { DocumentProcessor, getDocumentProcessor, createDocumentProcessor } from "./core/document-processor";
export type { ChunkConfig, DocumentChunk, ProcessedDocument } from "./core/document-processor";

export {
  getCachedEmbedding,
  setCachedEmbedding,
  getCachedRAGResponse,
  setCachedRAGResponse,
  invalidateRAGResponseCache,
  hashQuery,
} from "./core/context-cache";
export type { CacheResult } from "./core/context-cache";

// ── Indexers ──────────────────────────────────────────────────────────────────

export { BaseIndexer } from "./indexers/base-indexer";
export { getIndexerRegistry, initializeRegistry } from "./indexers/registry";
export type { IndexerConfig, IndexerContext, IndexResult, DeleteResult, BatchResult, ProgressCallback, IndexerPool } from "./indexers/types";

// ── Types ─────────────────────────────────────────────────────────────────────

export { AI_EMBEDDING_SOURCE_TYPES } from "./types/ai";
export type { AiEmbeddingSourceType, VectorSearchResult, VectorSearchHybridResult } from "./types/ai";
