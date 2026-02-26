/**
 * Document Processor - Chunking Service
 *
 * Processa documentos em chunks para indexação no vector store.
 *
 * Estratégia de chunking:
 * - Chunks de ~512 tokens (2048 caracteres)
 * - Overlap de 20% para manter contexto
 * - Preserva limites de parágrafos quando possível
 */

import { logger } from "../lib/logger";

import type { AiEmbeddingSourceType } from "../types/ai";

// ============================================
// TYPES
// ============================================

export interface ChunkConfig {
  chunkSize?: number;
  chunkOverlap?: number;
  minChunkSize?: number;
  preserveParagraphs?: boolean;
}

export interface DocumentChunk {
  content: string;
  index: number;
  metadata: ChunkMetadata;
}

export interface ChunkMetadata {
  sourceType: AiEmbeddingSourceType;
  sourceId: string;
  chunkIndex: number;
  totalChunks: number;
  startChar: number;
  endChar: number;
  tokenEstimate: number;
  [key: string]: unknown;
}

export interface ProcessedDocument {
  chunks: DocumentChunk[];
  totalChunks: number;
  totalTokens: number;
  sourceType: AiEmbeddingSourceType;
  sourceId: string;
}

// ============================================
// CONSTANTS
// ============================================

const DEFAULT_CHUNK_SIZE = 2048;
const DEFAULT_CHUNK_OVERLAP = 410;
const DEFAULT_MIN_CHUNK_SIZE = 100;

const PARAGRAPH_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? "];
const WORD_SEPARATORS = [" ", "\t"];

// ============================================
// DOCUMENT PROCESSOR
// ============================================

export class DocumentProcessor {
  private config: Required<ChunkConfig>;

  constructor(config: ChunkConfig = {}) {
    this.config = {
      chunkSize: config.chunkSize ?? DEFAULT_CHUNK_SIZE,
      chunkOverlap: config.chunkOverlap ?? DEFAULT_CHUNK_OVERLAP,
      minChunkSize: config.minChunkSize ?? DEFAULT_MIN_CHUNK_SIZE,
      preserveParagraphs: config.preserveParagraphs ?? true,
    };
  }

  process(
    content: string,
    sourceType: AiEmbeddingSourceType,
    sourceId: string,
    extraMetadata: Record<string, unknown> = {}
  ): ProcessedDocument {
    const startTime = Date.now();

    const cleanedContent = this.cleanText(content);
    const rawChunks = this.splitIntoChunks(cleanedContent);

    const chunks: DocumentChunk[] = rawChunks.map((chunk, index) => ({
      content: chunk.content,
      index,
      metadata: {
        sourceType,
        sourceId,
        chunkIndex: index,
        totalChunks: rawChunks.length,
        startChar: chunk.startChar,
        endChar: chunk.endChar,
        tokenEstimate: this.estimateTokens(chunk.content),
        ...extraMetadata,
      },
    }));

    const totalTokens = chunks.reduce(
      (sum, chunk) => sum + chunk.metadata.tokenEstimate,
      0
    );

    logger.info("Document processed", {
      sourceType,
      sourceId,
      totalChunks: chunks.length,
      totalTokens,
      latencyMs: Date.now() - startTime,
    });

    return { chunks, totalChunks: chunks.length, totalTokens, sourceType, sourceId };
  }

  processBatch(
    documents: Array<{
      content: string;
      sourceType: AiEmbeddingSourceType;
      sourceId: string;
      metadata?: Record<string, unknown>;
    }>
  ): ProcessedDocument[] {
    return documents.map((doc) =>
      this.process(doc.content, doc.sourceType, doc.sourceId, doc.metadata)
    );
  }

  private cleanText(text: string): string {
    return text
      .replace(/\r\n/g, "\n")
      .replace(/\r/g, "\n")
      .replace(/\t/g, " ")
      .replace(/ +/g, " ")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  }

  private splitIntoChunks(
    text: string
  ): Array<{ content: string; startChar: number; endChar: number }> {
    const chunks: Array<{ content: string; startChar: number; endChar: number }> = [];

    if (text.length <= this.config.chunkSize) {
      return [{ content: text, startChar: 0, endChar: text.length }];
    }

    let currentPos = 0;

    while (currentPos < text.length) {
      let endPos = currentPos + this.config.chunkSize;

      if (endPos >= text.length) {
        const lastChunk = text.slice(currentPos).trim();
        if (lastChunk.length >= this.config.minChunkSize) {
          chunks.push({ content: lastChunk, startChar: currentPos, endChar: text.length });
        }
        break;
      }

      if (this.config.preserveParagraphs) {
        const breakPoint = this.findBreakPoint(text, currentPos, endPos);
        if (breakPoint > currentPos) endPos = breakPoint;
      }

      const chunkContent = text.slice(currentPos, endPos).trim();

      if (chunkContent.length >= this.config.minChunkSize) {
        chunks.push({ content: chunkContent, startChar: currentPos, endChar: endPos });
      }

      currentPos = endPos - this.config.chunkOverlap;

      const lastChunkStart = chunks[chunks.length - 1]?.startChar ?? 0;
      if (currentPos <= lastChunkStart) currentPos = endPos;
    }

    return chunks;
  }

  private findBreakPoint(text: string, start: number, end: number): number {
    const searchRange = text.slice(start, end);

    for (const sep of PARAGRAPH_SEPARATORS) {
      const lastIndex = searchRange.lastIndexOf(sep);
      if (lastIndex > 0 && lastIndex > searchRange.length * 0.5) {
        return start + lastIndex + sep.length;
      }
    }

    for (const sep of WORD_SEPARATORS) {
      const lastIndex = searchRange.lastIndexOf(sep);
      if (lastIndex > 0 && lastIndex > searchRange.length * 0.7) {
        return start + lastIndex + 1;
      }
    }

    return end;
  }

  private estimateTokens(text: string): number {
    return Math.ceil(text.length / 3.5);
  }
}

// ============================================
// SINGLETON
// ============================================

let documentProcessorInstance: DocumentProcessor | null = null;

export function getDocumentProcessor(config?: ChunkConfig): DocumentProcessor {
  if (!documentProcessorInstance) {
    documentProcessorInstance = new DocumentProcessor(config);
  }
  return documentProcessorInstance;
}

export function createDocumentProcessor(config?: ChunkConfig): DocumentProcessor {
  return new DocumentProcessor(config);
}
