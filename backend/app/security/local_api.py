"""
backend/app/security/local_api.py
────────────────────────────────────────────────────────────────────────────────
Desktop-mode security middleware for the Quantiva local backend.

Provides:
  • LoopbackGuardMiddleware  — rejects non-loopback client IPs (AGENTS.md Rule 6)
  • IPCTokenAuthMiddleware   — constant-time X-Quantiva-Token validation
  • configure_desktop_security() — wires both middleware + strict CORS origins
"""

from __future__ import annotations

import hmac
import logging
import os

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.config import settings

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

DESKTOP_CORS_ORIGINS: list[str] = [
    "http://tauri.localhost",
    "https://tauri.localhost",
    "http://tauri.local",
    "https://tauri.local",
    "tauri://localhost",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

# Paths exempt from IPC token validation.
_TOKEN_EXEMPT_PATHS: frozenset[str] = frozenset({
    "/health",
    "/ready",
    "/api/v1/system/health",
})

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost"})
_LOOPBACK_HOST_HEADER_NAMES: frozenset[str] = frozenset({"127.0.0.1", "localhost"})
_TEST_HOST_HEADER_NAMES: frozenset[str] = frozenset({"test", "testserver"})
_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


# ── Shared IPC Auth & Loopback Helpers ────────────────────────────────────────

def resolve_ipc_token() -> str | None:
    """Resolve the active IPC token from environment or settings."""
    if "QUANTIVA_IPC_TOKEN" in os.environ:
        val = os.environ["QUANTIVA_IPC_TOKEN"].strip()
        return val or None
    raw = getattr(settings, "QUANTIVA_IPC_TOKEN", None)
    if raw is None:
        return None
    val = str(raw).strip()
    return val or None


def is_insecure_dev_allowed() -> bool:
    """Return True only when explicit insecure dev bypass is enabled."""
    if "QUANTIVA_ALLOW_INSECURE_DEV" in os.environ:
        return os.environ["QUANTIVA_ALLOW_INSECURE_DEV"].strip().lower() in _TRUTHY_VALUES
    return bool(getattr(settings, "QUANTIVA_ALLOW_INSECURE_DEV", False))


def is_testclient_allowed() -> bool:
    """Return True only when explicit ASGI testclient mode is enabled."""
    return os.environ.get("QUANTIVA_ALLOW_TESTCLIENT", "").strip().lower() in _TRUTHY_VALUES


def verify_ipc_token_value(provided: str | None, expected: str) -> bool:
    """Constant-time token comparison safe for arbitrary UTF-8 input."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def require_ipc_token_at_startup() -> None:
    """Fail closed at startup when QUANTIVA_IPC_TOKEN is absent without dev override."""
    if resolve_ipc_token() is None and not is_insecure_dev_allowed():
        raise RuntimeError(
            "QUANTIVA_IPC_TOKEN must be set to a non-empty secret at startup "
            "unless QUANTIVA_ALLOW_INSECURE_DEV=1 is explicitly configured."
        )


def is_valid_loopback_host_header(
    host_header: str | None,
    *,
    allow_testclient: bool = False,
) -> bool:
    """Validate an HTTP Host header against loopback hosts to block DNS rebinding."""
    if not host_header:
        return False
    if host_header != host_header.strip() or any(ch.isspace() for ch in host_header):
        return False
    if any(bad in host_header for bad in ("@", "/", "\\", "?", "#")):
        return False

    raw = host_header.lower()
    if raw.startswith("["):
        if raw == "[::1]":
            return True
        if raw.startswith("[::1]:"):
            port_str = raw[6:]
            return port_str.isdigit() and 1 <= int(port_str) <= 65535
        return False

    if ":" in raw:
        host, port_str = raw.split(":", 1)
        if ":" in port_str or not port_str.isdigit() or not (1 <= int(port_str) <= 65535):
            return False
    else:
        host = raw

    allowed_names = (
        _LOOPBACK_HOST_HEADER_NAMES | _TEST_HOST_HEADER_NAMES
        if allow_testclient
        else _LOOPBACK_HOST_HEADER_NAMES
    )
    return host in allowed_names


# ── Loopback Guard ────────────────────────────────────────────────────────────

class LoopbackGuardMiddleware(BaseHTTPMiddleware):
    """Reject non-loopback client IPs, missing client info, and DNS-rebinding Host headers.

    The Quantiva desktop backend MUST bind to ``127.0.0.1`` only.
    This middleware adds defence-in-depth by inspecting both the ASGI client
    address and the HTTP ``Host`` header.
    """

    def __init__(self, app, *, allow_testclient: bool | None = None) -> None:  # noqa: ANN001
        super().__init__(app)
        self._allow_testclient = allow_testclient

    async def dispatch(self, request: Request, call_next) -> Response:
        allow_tc = (
            self._allow_testclient
            if self._allow_testclient is not None
            else is_testclient_allowed()
        )
        allowed_clients = (
            _LOOPBACK_HOSTS | {"testclient"} if allow_tc else _LOOPBACK_HOSTS
        )

        client = request.client
        client_host = client.host if client else None

        if not client_host or client_host not in allowed_clients:
            logger.warning(
                "Rejected non-loopback request from %s %s",
                client_host,
                request.url.path,
            )
            return JSONResponse(
                status_code=403,
                content={"detail": "Only loopback connections are allowed."},
            )

        host_headers = request.headers.getlist("host")
        if len(host_headers) != 1 or not is_valid_loopback_host_header(
            host_headers[0], allow_testclient=allow_tc
        ):
            logger.warning(
                "Rejected request with untrusted Host header %r from %s %s",
                host_headers,
                client_host,
                request.url.path,
            )
            return JSONResponse(
                status_code=403,
                content={"detail": "Invalid or non-loopback Host header."},
            )

        return await call_next(request)


# ── IPC Token Auth ────────────────────────────────────────────────────────────

class IPCTokenAuthMiddleware(BaseHTTPMiddleware):
    """Validate the ``X-Quantiva-Token`` header injected by the Tauri shell.

    Every request except health-check endpoints and CORS preflight (OPTIONS)
    must carry a matching ``QUANTIVA_IPC_TOKEN``. Fails closed when no token is
    configured unless ``QUANTIVA_ALLOW_INSECURE_DEV=1`` is explicitly set.

    The comparison uses ``hmac.compare_digest`` for constant-time safety.
    """

    def __init__(
        self,
        app,  # noqa: ANN001
        *,
        token: str | None = None,
        allow_insecure_dev: bool | None = None,
    ) -> None:
        super().__init__(app)
        self._explicit_token: str | None = (
            token.strip() or None if token is not None else None
        )
        self._token_pinned = token is not None
        self._allow_insecure_dev = allow_insecure_dev

    async def dispatch(self, request: Request, call_next) -> Response:
        # Always let CORS preflight through.
        if request.method == "OPTIONS":
            return await call_next(request)

        # Exempt health-check paths.
        if request.url.path in _TOKEN_EXEMPT_PATHS:
            return await call_next(request)

        expected = (
            self._explicit_token if self._token_pinned else resolve_ipc_token()
        )
        allow_insecure = (
            self._allow_insecure_dev
            if self._allow_insecure_dev is not None
            else is_insecure_dev_allowed()
        )

        if not expected:
            if allow_insecure:
                return await call_next(request)
            return JSONResponse(
                status_code=401,
                content={
                    "detail": "Missing or unconfigured X-Quantiva-Token authentication."
                },
            )

        # Validate token in constant time.
        request_token = request.headers.get("X-Quantiva-Token", "")
        if not verify_ipc_token_value(request_token, expected):
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing or invalid X-Quantiva-Token header."},
            )

        return await call_next(request)


# ── Convenience wiring ────────────────────────────────────────────────────────

def configure_desktop_security(app) -> None:  # noqa: ANN001 — FastAPI
    """Add desktop security middleware for loopback, Host, and IPC token checks.

    Call this AFTER the base ``CORSMiddleware`` has been added so the
    execution order is:

        request → LoopbackGuard → IPCTokenAuth → CORS → route handler

    In Starlette, middleware added *last* executes *first* on the inbound
    path. So we add LoopbackGuard second (runs first) and IPCTokenAuth first
    (runs after loopback check but before CORS/route).
    """
    token = resolve_ipc_token()

    app.add_middleware(IPCTokenAuthMiddleware)
    app.add_middleware(LoopbackGuardMiddleware)

    logger.info(
        "Desktop security middleware enabled (token=%s)",
        "set" if token else "unset",
    )


def configure_web_security(app) -> None:  # noqa: ANN001 — FastAPI
    """Add token authentication for containerized web demo mode without loopback blocking."""
    token = resolve_ipc_token()
    app.add_middleware(IPCTokenAuthMiddleware)
    logger.info(
        "Web demo token security middleware enabled (token=%s)",
        "set" if token else "unset",
    )


__all__ = [
    "DESKTOP_CORS_ORIGINS",
    "IPCTokenAuthMiddleware",
    "LoopbackGuardMiddleware",
    "configure_desktop_security",
    "configure_web_security",
    "is_insecure_dev_allowed",
    "is_testclient_allowed",
    "is_valid_loopback_host_header",
    "require_ipc_token_at_startup",
    "resolve_ipc_token",
    "verify_ipc_token_value",
]
