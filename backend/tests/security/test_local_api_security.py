"""
backend/tests/security/test_local_api_security.py
────────────────────────────────────────────────────────────────────────────────
Tests for the desktop security middleware (Prompt P6.2).

Verifies:
  • IPC token authentication (401 without / wrong token, 200 with correct)
  • Health endpoint exemption from token auth
  • Loopback guard rejects non-loopback IPs
  • CORS origins constant completeness

Uses standalone Starlette apps to avoid the "Cannot add middleware after an
application has started" limitation of the main FastAPI app singleton.
"""

from __future__ import annotations

import hmac
from unittest.mock import patch

import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncBaseTransport, AsyncClient
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

from app.api.routes.dependencies import require_desktop_token, verify_desktop_token
from app.security.local_api import (
    DESKTOP_CORS_ORIGINS,
    IPCTokenAuthMiddleware,
    LoopbackGuardMiddleware,
    configure_desktop_security,
    require_ipc_token_at_startup,
)

TEST_TOKEN = "test-secret-token-p62"


# ── Helper: build a mini app with the security middleware ─────────────────────

def _build_secured_app(*, token: str = TEST_TOKEN) -> Starlette:
    """Build a Starlette app that mirrors the Quantiva health / protected structure."""

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def system_health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "app_version": "1.0.0-test"})

    async def protected(request: Request) -> JSONResponse:
        return JSONResponse({"data": "secret"})

    app = Starlette(
        routes=[
            Route("/health", health),
            Route("/api/v1/system/health", system_health),
            Route("/api/v1/system/hardware", protected),
            Route("/api/v1/data", protected),
        ],
    )
    # Add middleware: IPCTokenAuth first (runs second), LoopbackGuard second (runs first).
    app.add_middleware(IPCTokenAuthMiddleware, token=token)
    app.add_middleware(LoopbackGuardMiddleware)
    return app


@pytest_asyncio.fixture
async def secured_client():
    """ASGI test client wrapping a secured mini-app."""
    app = _build_secured_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
        yield ac


# ── Token Authentication Tests ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_request_without_token_returns_401(secured_client: AsyncClient):
    """Requests lacking the X-Quantiva-Token header should be rejected."""
    resp = await secured_client.get("/api/v1/system/hardware")
    assert resp.status_code == 401
    assert "X-Quantiva-Token" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_request_with_wrong_token_returns_401(secured_client: AsyncClient):
    """An incorrect token should be rejected."""
    resp = await secured_client.get(
        "/api/v1/system/hardware",
        headers={"X-Quantiva-Token": "wrong-token"},
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_request_with_valid_token_succeeds(secured_client: AsyncClient):
    """A correct token should pass the middleware and reach the route."""
    resp = await secured_client.get(
        "/api/v1/data",
        headers={"X-Quantiva-Token": TEST_TOKEN},
    )
    assert resp.status_code == 200
    assert resp.json() == {"data": "secret"}


@pytest.mark.asyncio
async def test_health_endpoint_exempt_from_token(secured_client: AsyncClient):
    """The /api/v1/system/health endpoint must be accessible without any token."""
    resp = await secured_client.get("/api/v1/system/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"


@pytest.mark.asyncio
async def test_root_health_endpoint_exempt(secured_client: AsyncClient):
    """The root /health endpoint must also be exempt."""
    resp = await secured_client.get("/health")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_health_with_token_still_works(secured_client: AsyncClient):
    """Health endpoint should also work WITH a token (redundant but valid)."""
    resp = await secured_client.get(
        "/api/v1/system/health",
        headers={"X-Quantiva-Token": TEST_TOKEN},
    )
    assert resp.status_code == 200


# ── Loopback Guard Tests ─────────────────────────────────────────────────────

class _FakeClientTransport(AsyncBaseTransport):
    """ASGI transport that injects a custom client tuple (or None) into the ASGI scope."""

    def __init__(self, app: Starlette, client_host: str | None) -> None:
        self._app = app
        self._client_host = client_host

    async def handle_async_request(self, request):
        async def scope_wrapper(scope, receive, send):
            scope["client"] = (
                (self._client_host, 12345) if self._client_host is not None else None
            )
            await self._app(scope, receive, send)

        inner = ASGITransport(app=scope_wrapper)
        return await inner.handle_async_request(request)


@pytest.mark.asyncio
async def test_loopback_guard_allows_127_0_0_1():
    """Requests from 127.0.0.1 should be allowed."""
    app = _build_secured_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
        resp = await ac.get(
            "/api/v1/data",
            headers={"X-Quantiva-Token": TEST_TOKEN},
        )
        assert resp.status_code == 200


@pytest.mark.asyncio
async def test_loopback_guard_rejects_non_loopback():
    """Requests from external IPs should be rejected with 403."""
    app = _build_secured_app()
    transport = _FakeClientTransport(app, "192.168.1.100")
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.get(
            "/api/v1/data",
            headers={"X-Quantiva-Token": TEST_TOKEN},
        )
        assert resp.status_code == 403
        assert "loopback" in resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_loopback_guard_rejects_public_ip():
    """Public IPs should be rejected."""
    app = _build_secured_app()
    transport = _FakeClientTransport(app, "8.8.8.8")
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
        resp = await ac.get("/health")
        assert resp.status_code == 403


@pytest.mark.asyncio
async def test_loopback_guard_rejects_none_client_host():
    """Requests with missing ASGI client (client=None) must be rejected with 403."""
    app = _build_secured_app()
    transport = _FakeClientTransport(app, None)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
        resp = await ac.get("/health")
        assert resp.status_code == 403
        assert "loopback" in resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_loopback_guard_rejects_testclient_unless_explicit_flag(monkeypatch):
    """testclient is rejected by default and allowed only under explicit test flag."""
    monkeypatch.delenv("QUANTIVA_ALLOW_TESTCLIENT", raising=False)
    app = _build_secured_app()
    transport = _FakeClientTransport(app, "testclient")
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
        resp = await ac.get("/health")
        assert resp.status_code == 403

    monkeypatch.setenv("QUANTIVA_ALLOW_TESTCLIENT", "1")
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        resp = await ac.get("/health")
        assert resp.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host_header,expected_status",
    [
        ("127.0.0.1", 200),
        ("127.0.0.1:8765", 200),
        ("localhost", 200),
        ("localhost:3000", 200),
        ("[::1]", 200),
        ("[::1]:8000", 200),
        ("evil.com", 403),
        ("evil.com:8000", 403),
        ("127.0.0.1.evil.com", 403),
        ("localhost.attacker.tld:8000", 403),
        ("127.0.0.1:99999", 403),
        ("user@127.0.0.1", 403),
        ("testserver", 403),
    ],
)
async def test_loopback_guard_validates_host_header(host_header: str, expected_status: int):
    """Host header validation mitigates DNS rebinding attacks."""
    app = _build_secured_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
        resp = await ac.get("/health", headers={"Host": host_header})
        assert resp.status_code == expected_status


# ── CORS Origins Constant & WebView2 Preflight ────────────────────────────────

def test_desktop_cors_origins_includes_tauri():
    """Verify the DESKTOP_CORS_ORIGINS list covers all required Tauri & WebView2 origins."""
    assert "http://tauri.localhost" in DESKTOP_CORS_ORIGINS
    assert "https://tauri.localhost" in DESKTOP_CORS_ORIGINS
    assert "tauri://localhost" in DESKTOP_CORS_ORIGINS
    assert "http://tauri.local" in DESKTOP_CORS_ORIGINS
    assert "https://tauri.local" in DESKTOP_CORS_ORIGINS
    assert "http://localhost:3000" in DESKTOP_CORS_ORIGINS
    assert "http://127.0.0.1:3000" in DESKTOP_CORS_ORIGINS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "origin,allowed",
    [
        ("http://tauri.localhost", True),
        ("https://tauri.localhost", True),
        ("tauri://localhost", True),
        ("https://evil.example", False),
    ],
)
async def test_webview2_cors_preflight_through_desktop_security(
    monkeypatch, origin: str, allowed: bool
):
    """CORS preflight from Windows WebView2 origins succeeds through desktop middleware."""
    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", TEST_TOKEN)
    monkeypatch.delenv("QUANTIVA_ALLOW_TESTCLIENT", raising=False)

    app = FastAPI()

    @app.get("/api/v1/data")
    async def data():
        return {"ok": True}

    app.add_middleware(
        CORSMiddleware,
        allow_origins=DESKTOP_CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    configure_desktop_security(app)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as ac:
        resp = await ac.options(
            "/api/v1/data",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "X-Quantiva-Token",
            },
        )
        assert (resp.headers.get("access-control-allow-origin") == origin) is allowed


# ── IPCTokenAuthMiddleware & require_desktop_token Fail-Closed Tests ──────────

@pytest.mark.asyncio
async def test_ipc_middleware_fails_closed_when_no_token(monkeypatch):
    """When no token is configured and insecure dev flag is unset, middleware fails closed."""
    monkeypatch.delenv("QUANTIVA_IPC_TOKEN", raising=False)
    monkeypatch.delenv("QUANTIVA_ALLOW_INSECURE_DEV", raising=False)

    async def home(request: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

    app = Starlette(routes=[Route("/", home)])
    app.add_middleware(IPCTokenAuthMiddleware, token=None)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
        resp = await ac.get("/")
        assert resp.status_code == 401

        resp_with_arbitrary = await ac.get("/", headers={"X-Quantiva-Token": "anything"})
        assert resp_with_arbitrary.status_code == 401


@pytest.mark.asyncio
async def test_ipc_middleware_allows_only_with_explicit_insecure_dev_flag(monkeypatch):
    """Explicit QUANTIVA_ALLOW_INSECURE_DEV=1 allows unconfigured local dev mode."""
    monkeypatch.delenv("QUANTIVA_IPC_TOKEN", raising=False)
    monkeypatch.setenv("QUANTIVA_ALLOW_INSECURE_DEV", "1")

    async def home(request: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

    app = Starlette(routes=[Route("/", home)])
    app.add_middleware(IPCTokenAuthMiddleware, token=None)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
        resp = await ac.get("/")
        assert resp.status_code == 200


@pytest.mark.asyncio
async def test_ipc_middleware_allows_options_preflight():
    """CORS preflight (OPTIONS) must pass without a token."""

    async def data(request: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

    app = Starlette(routes=[Route("/data", data, methods=["GET", "OPTIONS"])])
    app.add_middleware(IPCTokenAuthMiddleware, token="secret123")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
        resp = await ac.options("/data")
        # Must NOT be 401 — OPTIONS is always exempt.
        assert resp.status_code != 401


@pytest.mark.asyncio
async def test_empty_and_non_ascii_token_headers_rejected(secured_client: AsyncClient, monkeypatch):
    """Empty and non-ASCII X-Quantiva-Token values should be rejected cleanly with 401/False."""
    from fastapi import HTTPException
    from app.security.local_api import verify_ipc_token_value

    resp = await secured_client.get(
        "/api/v1/data",
        headers={"X-Quantiva-Token": ""},
    )
    assert resp.status_code == 401

    assert verify_ipc_token_value("tökén-secret", TEST_TOKEN) is False
    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", TEST_TOKEN)
    with pytest.raises(HTTPException) as exc_info:
        require_desktop_token("tökén-secret")
    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
async def test_require_desktop_token_uses_quantiva_ipc_token_and_constant_time(monkeypatch):
    """require_desktop_token reads QUANTIVA_IPC_TOKEN, fails closed, and uses hmac.compare_digest."""
    monkeypatch.delenv("QUANTIVA_IPC_TOKEN", raising=False)
    monkeypatch.delenv("QUANTIVA_ALLOW_INSECURE_DEV", raising=False)

    app = FastAPI()

    @app.get("/protected")
    async def protected(_tok: str = Depends(require_desktop_token)):
        return {"ok": True}

    assert verify_desktop_token is require_desktop_token

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
        # Unconfigured QUANTIVA_IPC_TOKEN rejects even non-empty arbitrary tokens.
        assert (await ac.get("/protected")).status_code == 401
        assert (
            await ac.get("/protected", headers={"X-Quantiva-Token": "arbitrary"})
        ).status_code == 401

        monkeypatch.setenv("QUANTIVA_IPC_TOKEN", "unified-secret-token")
        assert (
            await ac.get("/protected", headers={"X-Quantiva-Token": "wrong"})
        ).status_code == 401

        with patch("app.security.local_api.hmac.compare_digest", wraps=hmac.compare_digest) as spy:
            ok_resp = await ac.get(
                "/protected",
                headers={"X-Quantiva-Token": "unified-secret-token"},
            )
            assert ok_resp.status_code == 200
            spy.assert_called_once()


def test_startup_requires_ipc_token_unless_insecure_dev_override(monkeypatch):
    """Startup guard fails closed unless QUANTIVA_IPC_TOKEN or QUANTIVA_ALLOW_INSECURE_DEV=1 is set."""
    monkeypatch.delenv("QUANTIVA_IPC_TOKEN", raising=False)
    monkeypatch.delenv("QUANTIVA_ALLOW_INSECURE_DEV", raising=False)

    with pytest.raises(RuntimeError, match="QUANTIVA_IPC_TOKEN"):
        require_ipc_token_at_startup()

    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", "   ")
    with pytest.raises(RuntimeError, match="QUANTIVA_IPC_TOKEN"):
        require_ipc_token_at_startup()

    monkeypatch.setenv("QUANTIVA_ALLOW_INSECURE_DEV", "1")
    require_ipc_token_at_startup()

    monkeypatch.delenv("QUANTIVA_ALLOW_INSECURE_DEV", raising=False)
    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", "valid-startup-token")
    require_ipc_token_at_startup()


@pytest.mark.asyncio
async def test_desktop_app_excludes_legacy_saas_routes_and_rejects_bearer_fallback(monkeypatch):
    """SEC-06: Default desktop mode excludes legacy /api/v1/auth/* and rejects Bearer fallback."""
    from app.main import app as desktop_app

    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", "desktop-test-token")
    transport = ASGITransport(app=desktop_app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
        # Legacy SaaS auth route must not be mounted in default desktop mode
        login_resp = await ac.post("/api/v1/auth/login", json={"email": "a@b.c", "password": "pw"})
        assert login_resp.status_code == 404

        # Desktop document endpoint must reject Authorization: Bearer without X-Quantiva-Token
        doc_resp = await ac.get(
            "/api/v1/documents/nonexistent-id",
            headers={"Authorization": "Bearer fake-jwt-token"},
        )
        assert doc_resp.status_code == 401
