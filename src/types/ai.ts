/**
 * AI / RAG shared types.
 * Extracted from the original project's db/schema/ai.ts.
 */

export const AI_EMBEDDING_SOURCE_TYPES = [
  "project",
  "budget",
  "lead",
  "task",
  "proposal",
  "conversation",
  "document",
  "analysis",
  "team_member",
  "file",
  "milestone",
  "comment",
  "activity",
  "workflow",
  "cashflow",
  "sinapi",
  "sicro",
  "reference_table",
  "norm",
  "legislation",
  "curated_knowledge",
  "municipal_code",
] as const;

export type AiEmbeddingSourceType = (typeof AI_EMBEDDING_SOURCE_TYPES)[number];

export interface VectorSearchResult {
  id: string;
  content: string;
  sourceType: string;
  sourceId: string | null;
  metadata: Record<string, unknown>;
  similarity: number;
}

export interface VectorSearchHybridResult extends VectorSearchResult {
  poolSource: "tenant" | "shared";
}
