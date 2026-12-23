/**
 * Model binary cache: browser **Cache API** keyed by `filename + SHA256`.
 *
 * Why the SHA256 is part of the key: Phase 2 froze three re-exported variants
 * (`fp16`, `fp32_sim`, `int8_qdq`) whose file names are stable across rebuilds.
 * Keying only on the URL would happily serve a stale INT8 build after the
 * export pipeline changes the weights. Keying on
 * `sha256` makes a cache hit a *proof* that the bytes are the frozen artifact.
 *
 * Cache keys must be URLs (the Cache API rejects arbitrary strings), so the key
 * is a same-origin synthetic URL carrying both identity components.
 *
 * Degradation: outside a secure context `caches` is undefined and every call
 * falls back to a plain streaming `fetch` - the caller cannot tell the
 * difference except through `source` / `cached`.
 */

export const DEFAULT_CACHE_NAME = 'mask-edge-models-v1';
const CACHE_KEY_NAMESPACE = '/__mask-edge-model-cache__/';

export interface ModelLoadOptions {
  cacheName?: string;
  onProgress?: (loaded: number, total: number) => void;
  signal?: AbortSignal;
  /** Skipped automatically when `crypto.subtle` is unavailable (insecure context). */
  verifySha256?: boolean;
}

export interface ModelLoadResult {
  bytes: ArrayBuffer;
  /** `'cache'` = Cache API hit, `'network'` = fetched (and cached when possible). */
  source: 'cache' | 'network';
  /** Wall-clock time of this load call (including SHA256 verification). */
  loadMs: number;
  bytesLength: number;
  /** Content-Length reported by the server, or the effective length when unknown. */
  contentLength: number;
  cacheKey: string;
  sha256: string | null;
  sha256Verified: boolean;
  cached: boolean;
}

/** `basename` of a model URL, query string and fragment stripped. */
export function modelFileName(modelUrl: string): string {
  const withoutQuery = modelUrl.split('#')[0].split('?')[0];
  const segments = withoutQuery.split('/');
  return segments[segments.length - 1] ?? '';
}

/**
 * Cache key = same-origin URL + `?sha256=<frozen digest>`.
 * The filename stays in the path so DevTools/`caches.keys()` stay readable.
 */
export function buildCacheKey(fileName: string, sha256: string): string {
  const base = typeof location !== 'undefined' && location.href ? location.href : 'https://mask-edge.local/';
  const url = new URL(`${CACHE_KEY_NAMESPACE}${encodeURIComponent(fileName)}`, base);
  url.searchParams.set('sha256', sha256);
  return url.toString();
}

async function openCache(cacheName: string): Promise<Cache | null> {
  if (typeof caches === 'undefined') return null;
  try {
    return await caches.open(cacheName);
  } catch {
    return null;
  }
}

/** Delete every entry of the model cache (used to measure a genuinely cold load). */
export async function clearModelCache(cacheName: string = DEFAULT_CACHE_NAME): Promise<boolean> {
  if (typeof caches === 'undefined') return false;
  try {
    return await caches.delete(cacheName);
  } catch {
    return false;
  }
}

async function sha256Hex(bytes: ArrayBuffer): Promise<string | null> {
  if (typeof crypto === 'undefined' || !crypto.subtle) return null;
  try {
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
  } catch {
    return null;
  }
}

interface FetchedBytes {
  bytes: ArrayBuffer;
  contentLength: number;
}

/** Streaming download with `Content-Length`-derived progress. */
async function fetchWithProgress(
  modelUrl: string,
  onProgress?: (loaded: number, total: number) => void,
  signal?: AbortSignal,
): Promise<FetchedBytes> {
  const response = await fetch(modelUrl, signal ? { signal } : undefined);
  if (!response.ok) {
    throw new Error(`loadModelWithCache: HTTP ${response.status} ${response.statusText} for ${modelUrl}`);
  }
  const declaredLength = Number(response.headers.get('Content-Length') ?? '0');
  const contentLength = Number.isFinite(declaredLength) && declaredLength > 0 ? declaredLength : 0;

  if (!response.body) {
    const buffer = await response.arrayBuffer();
    onProgress?.(buffer.byteLength, contentLength || buffer.byteLength);
    return { bytes: buffer, contentLength: contentLength || buffer.byteLength };
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (!value) continue;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress?.(loaded, contentLength);
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return { bytes: merged.buffer, contentLength: contentLength || loaded };
}

/**
 * Load a model binary through the Cache API, verifying the frozen SHA256.
 *
 * A cache entry whose digest does not match the expected value is deleted and
 * re-fetched instead of trusted - this is the only place stale model bytes can
 * be detected.
 */
export async function loadModelWithCache(
  modelUrl: string,
  expectedSha256: string,
  options: ModelLoadOptions = {},
): Promise<ModelLoadResult> {
  const { cacheName = DEFAULT_CACHE_NAME, onProgress, signal, verifySha256 = true } = options;
  const startedAt = performance.now();
  const fileName = modelFileName(modelUrl);
  const cacheKey = buildCacheKey(fileName, expectedSha256);
  const cache = await openCache(cacheName);

  if (cache) {
    const hit = await cache.match(cacheKey);
    if (hit) {
      const bytes = await hit.arrayBuffer();
      const digest = verifySha256 ? await sha256Hex(bytes) : null;
      const verified = digest !== null && digest === expectedSha256;
      if (!verifySha256 || verified) {
        onProgress?.(bytes.byteLength, bytes.byteLength);
        return {
          bytes,
          source: 'cache',
          loadMs: performance.now() - startedAt,
          bytesLength: bytes.byteLength,
          contentLength: bytes.byteLength,
          cacheKey,
          sha256: digest ?? expectedSha256,
          sha256Verified: verified,
          cached: true,
        };
      }
      // Digest mismatch -> evict, never execute stale weights.
      console.warn(`[modelCache] evicting corrupted cache entry for ${fileName} (sha256 mismatch)`);
      await cache.delete(cacheKey);
    }
  }

  const fetched = await fetchWithProgress(modelUrl, onProgress, signal);
  const digest = verifySha256 ? await sha256Hex(fetched.bytes) : null;
  if (verifySha256 && digest !== null && digest !== expectedSha256) {
    throw new Error(
      `loadModelWithCache: SHA256 mismatch for ${fileName}\n  expected ${expectedSha256}\n  actual   ${digest}`,
    );
  }

  // `cached` must mean "these exact bytes are now in the Cache API", not "a
  // Cache object existed". A quota failure or an unverifiable digest must not
  // report a future fast start that will never happen.
  let storedInCache = false;
  const canPersist = !verifySha256 || digest !== null;
  if (cache && canPersist) {
    try {
      await cache.put(
        cacheKey,
        new Response(fetched.bytes, {
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(fetched.bytes.byteLength),
            'X-Model-Sha256': expectedSha256,
          },
        }),
      );
      storedInCache = true;
    } catch (error) {
      // Storage quota / private mode: a cache miss next time is acceptable.
      console.warn('[modelCache] cache.put failed, continuing without caching:', error);
    }
  } else if (cache) {
    // Never persist bytes we could not verify: a later cache hit would have to
    // trust an unverified digest, which defeats the frozen-model key contract.
    console.warn(`[modelCache] not caching ${fileName}: SHA256 verification unavailable`);
  }

  return {
    bytes: fetched.bytes,
    source: 'network',
    loadMs: performance.now() - startedAt,
    bytesLength: fetched.bytes.byteLength,
    contentLength: fetched.contentLength,
    cacheKey,
    sha256: digest,
    sha256Verified: digest !== null,
    cached: storedInCache,
  };
}
