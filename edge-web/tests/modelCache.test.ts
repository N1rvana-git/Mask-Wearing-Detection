import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { buildCacheKey, loadModelWithCache } from '../src/engine/modelCache';

const MODEL_FILE = 'yolo11n_mask_fp32_sim.onnx';
const PAYLOAD = new TextEncoder().encode('frozen-fp32-sim-model-bytes-v1');

interface FakeCache {
  store: Map<string, Response>;
  match: (key: string) => Promise<Response | undefined>;
  put: (key: string, response: Response) => Promise<void>;
  delete: (key: string) => Promise<boolean>;
}

function makeCache(): FakeCache {
  const store = new Map<string, Response>();
  return {
    store,
    async match(key: string): Promise<Response | undefined> {
      const hit = store.get(key);
      return hit ? hit.clone() : undefined;
    },
    async put(key: string, response: Response): Promise<void> {
      store.set(key, response.clone());
    },
    async delete(key: string): Promise<boolean> {
      return store.delete(key);
    },
  };
}

async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

let cache: FakeCache;

beforeEach(() => {
  cache = makeCache();
  vi.stubGlobal('location', { href: 'https://mask-edge.test/?e2e=1' });
  vi.stubGlobal('caches', {
    open: async (): Promise<FakeCache> => cache,
    delete: async (): Promise<boolean> => true,
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('loadModelWithCache: dirty-cache eviction', () => {
  it('detects a one-byte-tampered cache hit, evicts it, and re-fetches verified bytes', async () => {
    const good = PAYLOAD.buffer.slice(0) as ArrayBuffer;
    const expectedSha = await sha256Hex(good);
    const key = buildCacheKey(MODEL_FILE, expectedSha);
    const tampered = new Uint8Array(good.slice(0));
    tampered[0] ^= 0xff;
    cache.store.set(key, new Response(tampered));

    const fetchMock = vi.fn(async () => new Response(good));
    vi.stubGlobal('fetch', fetchMock);

    const result = await loadModelWithCache(`/models/${MODEL_FILE}`, expectedSha);

    expect(result.source).toBe('network');
    expect(result.sha256).toBe(expectedSha);
    expect(result.sha256Verified).toBe(true);
    expect(result.cached).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    // The dirty entry was deleted and the good bytes were re-persisted.
    expect(cache.store.has(key)).toBe(true);
    expect(new Uint8Array(await cache.store.get(key)!.arrayBuffer())).toEqual(new Uint8Array(good));
  });

  it('uses a clean cache hit without touching the network', async () => {
    const good = PAYLOAD.buffer.slice(0) as ArrayBuffer;
    const expectedSha = await sha256Hex(good);
    const key = buildCacheKey(MODEL_FILE, expectedSha);
    cache.store.set(key, new Response(good));
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);

    const result = await loadModelWithCache(`/models/${MODEL_FILE}`, expectedSha);
    expect(result.source).toBe('cache');
    expect(result.cached).toBe(true);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe('loadModelWithCache: cache truthfulness', () => {
  it('never writes unverified bytes and reports cached=false when SHA256 is unavailable', async () => {
    const good = PAYLOAD.buffer.slice(0) as ArrayBuffer;
    const expectedSha = await sha256Hex(good);
    vi.stubGlobal('crypto', {}); // simulates an insecure context with no SubtleCrypto
    vi.stubGlobal('fetch', vi.fn(async () => new Response(good)));

    const result = await loadModelWithCache(`/models/${MODEL_FILE}`, expectedSha);

    expect(result.source).toBe('network');
    expect(result.sha256).toBeNull();
    expect(result.sha256Verified).toBe(false);
    expect(result.cached).toBe(false);
    expect(cache.store.size).toBe(0);
  });

  it('reports cached=false when cache.put() fails (quota/private mode)', async () => {
    const good = PAYLOAD.buffer.slice(0) as ArrayBuffer;
    const expectedSha = await sha256Hex(good);
    vi.stubGlobal('fetch', vi.fn(async () => new Response(good)));
    cache.put = async (): Promise<void> => {
      throw new Error('QuotaExceededError');
    };
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);

    const result = await loadModelWithCache(`/models/${MODEL_FILE}`, expectedSha);

    expect(result.source).toBe('network');
    expect(result.cached).toBe(false);
    expect(result.sha256Verified).toBe(true);
    expect(warn).toHaveBeenCalledWith(
      expect.stringContaining('cache.put failed'),
      expect.any(Error),
    );
  });

  it('throws on a network payload whose digest does not match the frozen route', async () => {
    const good = PAYLOAD.buffer.slice(0) as ArrayBuffer;
    const expectedSha = await sha256Hex(good);
    const evil = new TextEncoder().encode('wrong-bytes').buffer;
    vi.stubGlobal('fetch', vi.fn(async () => new Response(evil)));

    await expect(loadModelWithCache(`/models/${MODEL_FILE}`, expectedSha)).rejects.toThrow(
      /SHA256 mismatch/,
    );
    expect(cache.store.size).toBe(0);
  });
});
