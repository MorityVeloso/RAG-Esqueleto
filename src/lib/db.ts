/**
 * PostgreSQL client for direct SQL execution.
 * Used for HNSW index management and bulk deletes in BaseIndexer + VectorStore.
 * Replaces drizzle-orm batchDb from the original project.
 */

import postgres from "postgres";

let pgClient: postgres.Sql | null = null;

export function getDb(): postgres.Sql {
  if (pgClient) return pgClient;

  const url = process.env.DATABASE_URL;
  if (!url) {
    throw new Error("DATABASE_URL environment variable not configured");
  }

  pgClient = postgres(url, {
    max: 3, // Small pool — only used for index management
    idle_timeout: 30,
  });

  return pgClient;
}

/**
 * Execute raw SQL with optional params.
 * Returns the number of affected rows.
 */
export async function executeSQL(
  query: string,
  params: unknown[] = []
): Promise<{ count: number }> {
  const db = getDb();
  const result = await db.unsafe(query, params as postgres.ParameterOrFragment<never>[]);
  return { count: result.length };
}

/**
 * Execute SQL inside a transaction.
 * Used by VectorStore.deleteAllBySourceType for statement_timeout control.
 */
export async function executeTransaction<T>(
  fn: (tx: postgres.TransactionSql) => Promise<T>
): Promise<T> {
  const db = getDb();
  return db.begin(fn);
}
