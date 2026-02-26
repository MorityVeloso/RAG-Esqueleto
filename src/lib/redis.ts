/**
 * Redis client wrapper.
 * Falls back gracefully when Redis is unavailable.
 */

import Redis from "ioredis";

let redisClient: Redis | null = null;
let redisAvailable: boolean | null = null;

function getRedisClient(): Redis | null {
  if (redisClient) return redisClient;

  const url = process.env.REDIS_URL;
  if (!url) return null;

  try {
    redisClient = new Redis(url, {
      lazyConnect: true,
      enableOfflineQueue: false,
      connectTimeout: 3000,
      maxRetriesPerRequest: 1,
    });

    redisClient.on("error", () => {
      redisAvailable = false;
    });

    return redisClient;
  } catch {
    return null;
  }
}

export async function isRedisAvailable(): Promise<boolean> {
  if (redisAvailable !== null) return redisAvailable;

  const client = getRedisClient();
  if (!client) {
    redisAvailable = false;
    return false;
  }

  try {
    await client.ping();
    redisAvailable = true;
    return true;
  } catch {
    redisAvailable = false;
    return false;
  }
}

export interface CacheSetOptions {
  ttl?: number; // seconds
}

export const cache = {
  async get<T>(key: string): Promise<T | null> {
    const client = getRedisClient();
    if (!client) return null;
    try {
      const value = await client.get(key);
      if (!value) return null;
      return JSON.parse(value) as T;
    } catch {
      return null;
    }
  },

  async set<T>(key: string, value: T, options?: CacheSetOptions): Promise<void> {
    const client = getRedisClient();
    if (!client) return;
    try {
      const serialized = JSON.stringify(value);
      if (options?.ttl) {
        await client.setex(key, options.ttl, serialized);
      } else {
        await client.set(key, serialized);
      }
    } catch {
      // ignore cache errors
    }
  },

  async invalidatePattern(pattern: string): Promise<number> {
    const client = getRedisClient();
    if (!client) return 0;
    try {
      const keys = await client.keys(pattern);
      if (keys.length === 0) return 0;
      await client.del(...keys);
      return keys.length;
    } catch {
      return 0;
    }
  },
};
