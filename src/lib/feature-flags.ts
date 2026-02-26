/**
 * Feature flags via environment variables.
 * Replaces the database-backed feature-flags from the original project.
 *
 * Set flags in .env:
 *   AI_INDEXING_ENABLED=true
 *   AI_SHARED_SEARCH_ENABLED=true
 */

const FLAG_ENV_MAP: Record<string, string> = {
  AI_INDEXING_ENABLED: "AI_INDEXING_ENABLED",
  AI_SHARED_SEARCH_ENABLED: "AI_SHARED_SEARCH_ENABLED",
};

/**
 * Check if a feature flag is enabled.
 * Returns true if the env var is set to "true" (case-insensitive).
 */
export async function isFeatureEnabled(flag: string): Promise<boolean> {
  const envKey = FLAG_ENV_MAP[flag] ?? flag;
  const value = process.env[envKey];
  return value?.toLowerCase() === "true";
}
