/**
 * BM25 Index - Text Search
 *
 * Implementação de BM25 para busca textual.
 * Usado para busca por termos técnicos como complemento ao vector search (hybrid retrieval).
 */

import { logger } from "../lib/logger";

// ============================================
// TYPES
// ============================================

export interface BM25Config {
  k1?: number; // Term frequency saturation (default: 1.2)
  b?: number;  // Length normalization (default: 0.75)
}

export interface IndexedDocument {
  id: string;
  content: string;
  metadata?: Record<string, unknown>;
}

export interface BM25SearchResult {
  id: string;
  content: string;
  score: number;
  metadata?: Record<string, unknown>;
}

// ============================================
// BM25 INDEX
// ============================================

export class BM25Index {
  private k1: number;
  private b: number;
  protected documents: Map<string, IndexedDocument>;
  private termFrequencies: Map<string, Map<string, number>>;
  private documentFrequencies: Map<string, number>;
  private documentLengths: Map<string, number>;
  private averageDocumentLength: number;
  private totalDocuments: number;

  constructor(config: BM25Config = {}) {
    this.k1 = config.k1 ?? 1.2;
    this.b = config.b ?? 0.75;
    this.documents = new Map();
    this.termFrequencies = new Map();
    this.documentFrequencies = new Map();
    this.documentLengths = new Map();
    this.averageDocumentLength = 0;
    this.totalDocuments = 0;
  }

  addDocument(doc: IndexedDocument): void {
    const tokens = this.tokenize(doc.content);

    this.documents.set(doc.id, doc);

    const termFreq = new Map<string, number>();
    for (const token of tokens) {
      termFreq.set(token, (termFreq.get(token) ?? 0) + 1);
    }
    this.termFrequencies.set(doc.id, termFreq);

    const uniqueTerms = new Set(tokens);
    for (const term of uniqueTerms) {
      this.documentFrequencies.set(
        term,
        (this.documentFrequencies.get(term) ?? 0) + 1
      );
    }

    this.documentLengths.set(doc.id, tokens.length);
    this.totalDocuments++;
    this.recalculateAverageLength();
  }

  addDocuments(docs: IndexedDocument[]): void {
    for (const doc of docs) {
      this.addDocument(doc);
    }
    logger.info("BM25 documents indexed", { count: docs.length });
  }

  removeDocument(docId: string): boolean {
    if (!this.documents.has(docId)) return false;

    const termFreq = this.termFrequencies.get(docId);
    if (termFreq) {
      for (const term of termFreq.keys()) {
        const df = this.documentFrequencies.get(term);
        if (df !== undefined) {
          if (df <= 1) {
            this.documentFrequencies.delete(term);
          } else {
            this.documentFrequencies.set(term, df - 1);
          }
        }
      }
    }

    this.documents.delete(docId);
    this.termFrequencies.delete(docId);
    this.documentLengths.delete(docId);
    this.totalDocuments--;
    this.recalculateAverageLength();

    return true;
  }

  search(query: string, limit: number = 10): BM25SearchResult[] {
    const queryTokens = this.tokenize(query);
    if (queryTokens.length === 0) return [];

    const scores: Map<string, number> = new Map();

    for (const [docId, termFreq] of this.termFrequencies) {
      let score = 0;

      for (const term of queryTokens) {
        const tf = termFreq.get(term) ?? 0;
        if (tf === 0) continue;

        const df = this.documentFrequencies.get(term) ?? 0;
        const docLength = this.documentLengths.get(docId) ?? 0;

        const idf = Math.log(
          (this.totalDocuments - df + 0.5) / (df + 0.5) + 1
        );

        const numerator = tf * (this.k1 + 1);
        const denominator =
          tf +
          this.k1 *
            (1 - this.b + this.b * (docLength / this.averageDocumentLength));

        score += idf * (numerator / denominator);
      }

      if (score > 0) scores.set(docId, score);
    }

    return Array.from(scores.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, limit)
      .map(([docId, score]) => {
        const doc = this.documents.get(docId)!;
        return { id: doc.id, content: doc.content, score, metadata: doc.metadata };
      });
  }

  private tokenize(text: string): string[] {
    return text
      .toLowerCase()
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/[^\w\s]/g, " ")
      .split(/\s+/)
      .filter((token) => token.length > 1);
  }

  private recalculateAverageLength(): void {
    if (this.totalDocuments === 0) {
      this.averageDocumentLength = 0;
      return;
    }
    let totalLength = 0;
    for (const length of this.documentLengths.values()) {
      totalLength += length;
    }
    this.averageDocumentLength = totalLength / this.totalDocuments;
  }

  clear(): void {
    this.documents.clear();
    this.termFrequencies.clear();
    this.documentFrequencies.clear();
    this.documentLengths.clear();
    this.averageDocumentLength = 0;
    this.totalDocuments = 0;
  }

  getStats(): { totalDocuments: number; totalTerms: number; averageDocumentLength: number } {
    return {
      totalDocuments: this.totalDocuments,
      totalTerms: this.documentFrequencies.size,
      averageDocumentLength: this.averageDocumentLength,
    };
  }

  serialize(): string {
    return JSON.stringify({
      k1: this.k1,
      b: this.b,
      documents: Array.from(this.documents.entries()),
      termFrequencies: Array.from(this.termFrequencies.entries()).map(
        ([docId, freqs]) => [docId, Array.from(freqs.entries())]
      ),
      documentFrequencies: Array.from(this.documentFrequencies.entries()),
      documentLengths: Array.from(this.documentLengths.entries()),
      averageDocumentLength: this.averageDocumentLength,
      totalDocuments: this.totalDocuments,
    });
  }

  static deserialize(json: string): BM25Index {
    const data = JSON.parse(json);
    const index = new BM25Index({ k1: data.k1, b: data.b });

    index.documents = new Map(data.documents);
    index.termFrequencies = new Map(
      data.termFrequencies.map(([docId, freqs]: [string, [string, number][]]) => [
        docId,
        new Map(freqs),
      ])
    );
    index.documentFrequencies = new Map(data.documentFrequencies);
    index.documentLengths = new Map(data.documentLengths);
    index.averageDocumentLength = data.averageDocumentLength;
    index.totalDocuments = data.totalDocuments;

    return index;
  }
}

// ============================================
// SINGLETON
// ============================================

let bm25Instance: BM25Index | null = null;

export function getBM25Index(config?: BM25Config): BM25Index {
  if (!bm25Instance) {
    bm25Instance = new BM25Index(config);
  }
  return bm25Instance;
}

export function createBM25Index(config?: BM25Config): BM25Index {
  return new BM25Index(config);
}
