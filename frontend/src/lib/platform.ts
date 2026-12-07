/**
 * frontend/src/lib/platform.ts
 * ─────────────────────────────────────────────────────────────────────────────
 * Runtime Shell Abstraction (Tauri 2 Desktop vs. Containerized Web Browser).
 *
 * Isolates all `window.__TAURI_INTERNALS__` / `window.__TAURI__` checks and
 * native IPC invocations from application components and API clients so Quantiva
 * can run identically either inside the Windows Tauri shell or as a standalone
 * browser web app over Docker Compose.
 */

export type RuntimePlatform = 'tauri-desktop' | 'web';

export interface WebBackendDefaults {
  baseUrl: string;
  ipcToken: string;
}

/**
 * Returns true when running inside a Tauri 2 desktop webview.
 */
export function isTauriDesktop(): boolean {
  return (
    typeof window !== 'undefined' &&
    ('__TAURI_INTERNALS__' in window || '__TAURI__' in window)
  );
}

/**
 * Returns true when running in a standard web browser (non-Tauri).
 */
export function isWebMode(): boolean {
  return !isTauriDesktop();
}

/**
 * Returns the active runtime shell identifier.
 */
export function getRuntimePlatform(): RuntimePlatform {
  return isTauriDesktop() ? 'tauri-desktop' : 'web';
}

/**
 * Invokes a native Tauri IPC command when hosted in the desktop shell.
 * Rejects cleanly in standard browser environments.
 */
export async function invokeTauriCommand<T>(
  command: string,
  args: Record<string, unknown> = {},
): Promise<T> {
  if (typeof window !== 'undefined') {
    const internals = (
      window as unknown as {
        __TAURI_INTERNALS__?: {
          invoke: (cmd: string, args?: Record<string, unknown>) => Promise<T>;
        };
      }
    ).__TAURI_INTERNALS__;
    if (internals && typeof internals.invoke === 'function') {
      return await internals.invoke(command, args);
    }

    const tauriGlobal = (
      window as unknown as {
        __TAURI__?: {
          core?: {
            invoke: (cmd: string, args?: Record<string, unknown>) => Promise<T>;
          };
        };
      }
    ).__TAURI__;
    if (tauriGlobal?.core && typeof tauriGlobal.core.invoke === 'function') {
      return await tauriGlobal.core.invoke(command, args);
    }
  }

  throw new Error(
    `Tauri IPC command "${command}" is unavailable in browser web mode.`,
  );
}

/**
 * Resolves backend API base URL and authentication token for non-Tauri browser sessions.
 *
 * In containerized web-demo builds (`NEXT_PUBLIC_WEB_DEMO=true` with unset or
 * `/api/v1` `NEXT_PUBLIC_API_URL`), returns an empty `baseUrl` so every fetch,
 * Axios request, and SSE stream routes through same-origin `/api/v1/...` on
 * port 3000 and is proxied to the FastAPI container by Next.js rewrites.
 */
export function resolveWebBackendDefaults(): WebBackendDefaults {
  const isWebDemo = process.env.NEXT_PUBLIC_WEB_DEMO === 'true';
  const rawApiUrl = (process.env.NEXT_PUBLIC_API_URL ?? '').trim();
  const defaultToken = isWebDemo ? 'quantiva-web-demo-token' : 'dev-local-token';
  const ipcToken =
    (process.env.NEXT_PUBLIC_DESKTOP_TOKEN ?? '').trim() || defaultToken;

  if (
    isWebDemo &&
    (!rawApiUrl || rawApiUrl === '/api/v1' || rawApiUrl === 'same-origin')
  ) {
    return {
      baseUrl: '',
      ipcToken,
    };
  }

  const cleaned = (rawApiUrl || 'http://127.0.0.1:8000')
    .replace(/\/+$/, '')
    .replace(/\/api\/v1$/, '');

  return {
    baseUrl: cleaned,
    ipcToken,
  };
}
