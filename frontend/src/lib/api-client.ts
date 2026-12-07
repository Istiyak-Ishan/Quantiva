/**
 * frontend/src/lib/api-client.ts
 * ─────────────────────────────────────────────────────────────────────────────
 * Centralized Runtime-Aware API Client for Quantiva (Tauri 2 Desktop + Web).
 *
 * Supports both:
 * 1. Tauri 2 Desktop Shell:
 *    Retrieves dynamic backend URL and IPC token via Tauri's
 *    `invoke("get_backend_connection_info")`. Fails closed (throws) if Tauri IPC fails.
 * 2. Browser Dev / Containerized Web Demo (`window.__TAURI_INTERNALS__` absent):
 *    Delegates to `resolveWebBackendDefaults()` (`NEXT_PUBLIC_API_URL`, same-origin
 *    `/api/v1` proxy in Docker web mode, or `http://127.0.0.1:8000` in dev mode).
 *
 * Automatically injects the `X-Quantiva-Token` header on all HTTP requests
 * and SSE streams (`fetchEventSource` / `ReadableStream`).
 */

import {
  getRuntimePlatform,
  invokeTauriCommand as invokePlatformTauriCommand,
  isTauriDesktop,
  isWebMode,
  resolveWebBackendDefaults,
} from './platform';

export { getRuntimePlatform, isTauriDesktop, isWebMode, resolveWebBackendDefaults };

export interface BackendConnectionInfo {
  baseUrl: string;
  ipcToken: string;
}

export interface SSEMessageEvent {
  id?: string;
  event: string;
  data: string;
}

export interface FetchEventSourceOptions {
  headers?: Record<string, string>;
  method?: string;
  body?: BodyInit | null;
  signal?: AbortSignal;
  onOpen?: (response: Response) => void | Promise<void>;
  onMessage?: (event: SSEMessageEvent) => void;
  onError?: (error: unknown) => void;
  onClose?: () => void;
}

export interface DesktopEventSourceLike {
  onopen: ((event: Event) => void) | null;
  onmessage: ((event: MessageEvent) => void) | null;
  onerror: ((event: Event | MessageEvent) => void) | null;
  close: () => void;
}

let cachedConnectionInfo: BackendConnectionInfo | null = null;
let connectionPromise: Promise<BackendConnectionInfo> | null = null;
let cacheGeneration = 0;

/**
 * Invalidates cached backend connection info (used before/after backend restarts).
 */
export function invalidateConnectionCache(): void {
  cacheGeneration += 1;
  cachedConnectionInfo = null;
  connectionPromise = null;
}

/**
 * Compatibility alias for `invalidateConnectionCache`.
 */
export const resetConnectionInfoCache = invalidateConnectionCache;

/**
 * Safely invokes a Tauri IPC command via the platform abstraction bridge.
 */
export async function invokeTauriCommand<T>(
  command: string,
  args: Record<string, unknown> = {},
): Promise<T> {
  if (command === 'restart_backend') {
    invalidateConnectionCache();
  }

  try {
    return await invokePlatformTauriCommand<T>(command, args);
  } finally {
    if (command === 'restart_backend') {
      invalidateConnectionCache();
    }
  }
}

/**
 * Retrieves backend connection info (baseUrl and IPC authentication token).
 * In Tauri desktop mode (`window.__TAURI_INTERNALS__` present): queries Rust IPC and throws on failure.
 * In web/container mode (`window.__TAURI_INTERNALS__` absent): resolves via `resolveWebBackendDefaults()`.
 */
export async function getBackendConnectionInfo(): Promise<BackendConnectionInfo> {
  if (cachedConnectionInfo) {
    return cachedConnectionInfo;
  }
  if (connectionPromise) {
    return connectionPromise;
  }

  const gen = cacheGeneration;
  const pending = (async () => {
    let resolved: BackendConnectionInfo;

    if (isTauriDesktop()) {
      let info: BackendConnectionInfo;
      try {
        info = await invokeTauriCommand<BackendConnectionInfo>(
          'get_backend_connection_info',
        );
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        throw new Error(
          `Failed to retrieve backend connection info via Tauri IPC: ${detail}`,
        );
      }

      if (!info?.baseUrl || !info?.ipcToken) {
        throw new Error(
          'Tauri desktop shell returned incomplete backend connection info (missing baseUrl or ipcToken).',
        );
      }

      resolved = {
        baseUrl: info.baseUrl.replace(/\/+$/, ''),
        ipcToken: info.ipcToken,
      };
    } else {
      resolved = resolveWebBackendDefaults();
    }

    if (gen === cacheGeneration) {
      cachedConnectionInfo = resolved;
    }
    return resolved;
  })();

  connectionPromise = pending;
  try {
    return await pending;
  } finally {
    if (gen === cacheGeneration && connectionPromise === pending) {
      connectionPromise = null;
    }
  }
}

/**
 * Resolves a full backend URL from a relative or absolute path.
 */
export function resolveBackendUrl(path: string, baseUrl: string): string {
  if (path.startsWith('http://') || path.startsWith('https://')) {
    return path;
  }
  const cleanBase = baseUrl.replace(/\/+$/, '');
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  if (cleanPath.startsWith('/api/v1')) {
    return `${cleanBase}${cleanPath}`;
  }
  return `${cleanBase}/api/v1${cleanPath}`;
}

/**
 * Desktop-aware fetch wrapper that automatically injects X-Quantiva-Token
 * and points to the correct backend host/port.
 */
export async function desktopFetch(
  path: string,
  init: RequestInit = {},
): Promise<Response> {
  const connection = await getBackendConnectionInfo();
  const url = resolveBackendUrl(path, connection.baseUrl);

  const headers = new Headers(init.headers || {});
  if (!headers.has('X-Quantiva-Token') && connection.ipcToken) {
    headers.set('X-Quantiva-Token', connection.ipcToken);
  }
  if (!headers.has('Accept')) {
    headers.set('Accept', 'application/json');
  }

  return await fetch(url, {
    ...init,
    headers,
  });
}

/**
 * Streams Server-Sent Events (SSE) over HTTP fetch with X-Quantiva-Token injection.
 * Works natively in both Tauri webviews and browsers where standard EventSource
 * cannot attach custom authentication headers.
 */
export async function fetchEventSource(
  path: string,
  options: FetchEventSourceOptions,
): Promise<() => void> {
  const controller = new AbortController();
  const signal = options.signal
    ? AbortSignal.any([controller.signal, options.signal])
    : controller.signal;

  (async () => {
    try {
      const connection = await getBackendConnectionInfo();
      const url = resolveBackendUrl(path, connection.baseUrl);

      const headers = new Headers(options.headers || {});
      headers.set('Accept', 'text/event-stream');
      if (!headers.has('X-Quantiva-Token') && connection.ipcToken) {
        headers.set('X-Quantiva-Token', connection.ipcToken);
      }

      const response = await fetch(url, {
        method: options.method || 'GET',
        headers,
        body: options.body,
        signal,
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(
          `SSE request failed with status ${response.status}: ${errorText}`,
        );
      }

      if (options.onOpen) {
        await options.onOpen(response);
      }

      if (!response.body) {
        throw new Error('ReadableStream body not supported or null in response.');
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let eventType = 'message';
      let eventId: string | undefined = undefined;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() || '';

        for (const line of lines) {
          if (!line.trim()) {
            eventType = 'message';
            eventId = undefined;
            continue;
          }

          if (line.startsWith(':')) {
            // SSE comment / ping line
            continue;
          }

          if (line.startsWith('event:')) {
            eventType = line.slice(6).trim();
            continue;
          }

          if (line.startsWith('id:')) {
            eventId = line.slice(3).trim();
            continue;
          }

          if (line.startsWith('data:')) {
            const data = line.slice(5).trim();
            if (options.onMessage) {
              options.onMessage({
                id: eventId,
                event: eventType,
                data,
              });
            }
          }
        }
      }

      if (options.onClose) {
        options.onClose();
      }
    } catch (err) {
      if (!signal.aborted && options.onError) {
        options.onError(err);
      }
    }
  })();

  return () => {
    controller.abort();
  };
}

/**
 * Creates an EventSource-compatible object powered by fetchEventSource
 * that attaches the required `X-Quantiva-Token` header for desktop streaming.
 */
export function createDesktopSSE(
  path: string,
  options: {
    headers?: Record<string, string>;
    method?: string;
    body?: BodyInit | null;
  } = {},
): DesktopEventSourceLike {
  let isClosed = false;
  let abortStream: (() => void) | null = null;

  const instance: DesktopEventSourceLike = {
    onopen: null,
    onmessage: null,
    onerror: null,
    close: () => {
      isClosed = true;
      if (abortStream) {
        abortStream();
        abortStream = null;
      }
    },
  };

  void fetchEventSource(path, {
    headers: options.headers,
    method: options.method,
    body: options.body,
    onOpen: () => {
      if (isClosed) return;
      if (instance.onopen) {
        instance.onopen(new Event('open'));
      }
    },
    onMessage: (evt) => {
      if (isClosed) return;
      if (instance.onmessage) {
        instance.onmessage(
          new MessageEvent(evt.event, {
            data: evt.data,
            lastEventId: evt.id,
          }),
        );
      }
    },
    onError: (err) => {
      if (isClosed) return;
      if (instance.onerror) {
        const event = new MessageEvent('error', {
          data: JSON.stringify({ error: String(err) }),
        });
        instance.onerror(event);
      }
    },
    onClose: () => {
      isClosed = true;
    },
  }).then((closer) => {
    if (isClosed) {
      closer();
    } else {
      abortStream = closer;
    }
  });

  return instance;
}

/**
 * High-level JSON helper methods.
 */
export const desktopApiClient = {
  fetch: desktopFetch,
  fetchEventSource,
  createDesktopSSE,

  async get<T>(path: string, options?: RequestInit): Promise<T> {
    const res = await desktopFetch(path, { ...options, method: 'GET' });
    if (!res.ok) {
      const err = await res.text();
      throw new Error(`GET ${path} failed (${res.status}): ${err}`);
    }
    return (await res.json()) as T;
  },

  async post<T>(
    path: string,
    data?: unknown,
    options?: RequestInit,
  ): Promise<T> {
    const headers = new Headers(options?.headers || {});
    let body: BodyInit | undefined = undefined;

    if (data instanceof FormData) {
      body = data;
    } else if (data !== undefined) {
      if (!headers.has('Content-Type')) {
        headers.set('Content-Type', 'application/json');
      }
      body = JSON.stringify(data);
    }

    const res = await desktopFetch(path, {
      ...options,
      method: 'POST',
      headers,
      body,
    });
    if (!res.ok) {
      const err = await res.text();
      throw new Error(`POST ${path} failed (${res.status}): ${err}`);
    }
    return (await res.json()) as T;
  },

  async put<T>(path: string, data?: unknown, options?: RequestInit): Promise<T> {
    const headers = new Headers(options?.headers || {});
    let body: BodyInit | undefined = undefined;

    if (data instanceof FormData) {
      body = data;
    } else if (data !== undefined) {
      if (!headers.has('Content-Type')) {
        headers.set('Content-Type', 'application/json');
      }
      body = JSON.stringify(data);
    }

    const res = await desktopFetch(path, {
      ...options,
      method: 'PUT',
      headers,
      body,
    });
    if (!res.ok) {
      const err = await res.text();
      throw new Error(`PUT ${path} failed (${res.status}): ${err}`);
    }
    return (await res.json()) as T;
  },

  async delete<T>(path: string, options?: RequestInit): Promise<T> {
    const res = await desktopFetch(path, { ...options, method: 'DELETE' });
    if (!res.ok) {
      const err = await res.text();
      throw new Error(`DELETE ${path} failed (${res.status}): ${err}`);
    }
    if (res.status === 204) {
      return null as T;
    }
    return (await res.json()) as T;
  },
};
