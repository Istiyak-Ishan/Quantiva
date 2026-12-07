"""Quantiva Hardened Python AST Sandbox MCP Server.

Exposes Quantiva's :class:`~app.security.sandbox.LocalPythonSandbox` over the
standard Model Context Protocol (MCP) using ``stdio`` or loopback-authenticated
``SSE`` transports so external enterprise agents (such as Claude Desktop) can
run deterministic Python data analysis safely without gaining access to host
files, network sockets, arbitrary modules, or unbounded compute.

Security guarantees enforced on every request:
1. All code MUST pass :func:`app.security._sandbox_worker.validate_python_code`
   (both pre-spawn and re-validated inside the isolated ``python -I`` worker).
2. Execution ALWAYS occurs inside a scrubbed, Win32 Job Object / POSIX rlimit
   constrained subprocess — never in-process inside the MCP server.
3. SSE mode refuses non-loopback bind addresses (never ``0.0.0.0``), verifies
   ``Host`` headers against DNS rebinding, and enforces constant-time
   ``X-Quantiva-Token`` / ``Authorization: Bearer`` authentication on all
   non-health endpoints.
4. Stdio mode routes all server logs exclusively to ``sys.stderr`` so JSON-RPC
   frames on ``sys.stdout`` remain uncorrupted.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sys
from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import uvicorn
from mcp.server import MCPServer
from mcp.server.sse import TransportSecuritySettings
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from app.config import settings
from app.security._sandbox_worker import (
    _ALLOWED_OPEN_MODES,
    _MAX_AST_DEPTH,
    _MAX_AST_NODES,
    _MAX_EXPONENT,
    _MAX_PAYLOAD_BYTES,
    _MAX_REPEAT,
    _MAX_SHIFT,
    BLOCKED_ATTRIBUTES,
    BLOCKED_CALLS,
    BLOCKED_MODULES,
    DYNAMIC_ATTRIBUTE_CALLS,
    SAFE_MODULES,
    SAFE_SUBMODULES,
)
from app.security.local_api import (
    is_insecure_dev_allowed,
    is_testclient_allowed,
    is_valid_loopback_host_header,
    resolve_ipc_token,
    verify_ipc_token_value,
)
from app.security.sandbox import (
    DEFAULT_MAX_MEMORY_MB,
    LocalPythonSandbox,
    SandboxValidationError,
)

logger = logging.getLogger(__name__)

# ── Server Hard Ceilings ──────────────────────────────────────────────────────

HARD_MAX_TIMEOUT_SECONDS: float = 60.0
HARD_MAX_CODE_BYTES: int = _MAX_PAYLOAD_BYTES
HARD_MAX_OUTPUT_BYTES: int = 262_144
HARD_MAX_MEMORY_MB: int = 1024
HARD_MAX_CONCURRENT_EXECUTIONS: int = 16
DEFAULT_SSE_HOST: str = "127.0.0.1"
DEFAULT_SSE_PORT: int = 8766

_ALLOWED_BIND_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_LOOPBACK_CLIENT_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost"})
_RECURSION_LIMIT: int = 300
_INT_MAX_STR_DIGITS: int = 4300

ASGIReceive = Callable[[], Awaitable[MutableMapping[str, Any]]]
ASGISend = Callable[[MutableMapping[str, Any]], Awaitable[None]]
ASGIApp = Callable[[MutableMapping[str, Any], ASGIReceive, ASGISend], Awaitable[None]]


# ── Host & Token Helpers ──────────────────────────────────────────────────────

def validate_loopback_host(host: str) -> str:
    """Validate that *host* resolves to loopback only (never ``0.0.0.0``)."""
    if not isinstance(host, str):
        raise ValueError("Bind host must be a string.")
    normalized = host.strip()
    if normalized == "[::1]":
        normalized = "::1"
    if normalized.lower() not in _ALLOWED_BIND_HOSTS:
        raise ValueError(
            f"Refusing non-loopback bind host {host!r}. "
            "Quantiva MCP SSE must bind strictly to loopback (127.0.0.1, localhost, or ::1)."
        )
    return "localhost" if normalized.lower() == "localhost" else normalized


def resolve_mcp_auth_token(explicit_token: str | None = None) -> str | None:
    """Resolve the active MCP bearer/IPC token from argument, env, or settings."""
    if explicit_token is not None:
        cleaned = explicit_token.strip()
        if cleaned:
            return cleaned
    env_mcp = os.environ.get("QUANTIVA_MCP_TOKEN", "").strip()
    if env_mcp:
        return env_mcp
    return resolve_ipc_token()


# ── Configuration ─────────────────────────────────────────────────────────────

@dataclass(slots=True)
class SandboxMCPConfig:
    """Validated runtime configuration for the Quantiva Sandbox MCP Server."""

    data_dir: Path | None = None
    default_timeout_seconds: float = 15.0
    max_timeout_seconds: float = 30.0
    max_code_bytes: int = 32_000
    max_output_bytes: int = 65_536
    max_memory_mb: int = DEFAULT_MAX_MEMORY_MB
    max_concurrent_executions: int = 4
    sse_host: str = DEFAULT_SSE_HOST
    sse_port: int = DEFAULT_SSE_PORT
    auth_token: str | None = None
    allow_insecure_dev: bool | None = None
    allow_testclient: bool | None = None

    def __post_init__(self) -> None:
        self.sse_host = validate_loopback_host(self.sse_host)
        if not (1 <= int(self.sse_port) <= 65535):
            raise ValueError("sse_port must be between 1 and 65535.")
        self.sse_port = int(self.sse_port)

        self.default_timeout_seconds = float(self.default_timeout_seconds)
        self.max_timeout_seconds = float(self.max_timeout_seconds)
        if (
            not math.isfinite(self.default_timeout_seconds)
            or not math.isfinite(self.max_timeout_seconds)
            or self.default_timeout_seconds <= 0
            or self.default_timeout_seconds > self.max_timeout_seconds
            or self.max_timeout_seconds > HARD_MAX_TIMEOUT_SECONDS
        ):
            raise ValueError(
                f"Timeouts must satisfy 0 < default <= max <= {HARD_MAX_TIMEOUT_SECONDS:g}s."
            )

        self.max_code_bytes = int(self.max_code_bytes)
        if not (1 <= self.max_code_bytes <= HARD_MAX_CODE_BYTES):
            raise ValueError(f"max_code_bytes must be between 1 and {HARD_MAX_CODE_BYTES}.")

        self.max_output_bytes = int(self.max_output_bytes)
        if not (256 <= self.max_output_bytes <= HARD_MAX_OUTPUT_BYTES):
            raise ValueError(
                f"max_output_bytes must be between 256 and {HARD_MAX_OUTPUT_BYTES}."
            )

        self.max_memory_mb = int(self.max_memory_mb)
        if not (64 <= self.max_memory_mb <= HARD_MAX_MEMORY_MB):
            raise ValueError(f"max_memory_mb must be between 64 and {HARD_MAX_MEMORY_MB}.")

        self.max_concurrent_executions = int(self.max_concurrent_executions)
        if not (1 <= self.max_concurrent_executions <= HARD_MAX_CONCURRENT_EXECUTIONS):
            raise ValueError(
                "max_concurrent_executions must be between 1 and "
                f"{HARD_MAX_CONCURRENT_EXECUTIONS}."
            )

        if self.auth_token is not None:
            cleaned = self.auth_token.strip()
            self.auth_token = cleaned or None

        base_dir = Path(self.data_dir) if self.data_dir is not None else Path(settings.QUANTIVA_DATA_DIR)
        self.data_dir = base_dir.resolve()


def build_sandbox_policy_manifest(config: SandboxMCPConfig) -> dict[str, Any]:
    """Return a structured manifest of all AST and OS isolation guardrails."""
    return {
        "sandbox_engine": "Quantiva LocalPythonSandbox",
        "isolation": {
            "python_isolated_mode": True,
            "windows_job_object": True,
            "posix_rlimit": True,
            "network_access": False,
            "host_filesystem_writes": False,
            "subprocess_spawn": False,
            "class_definitions": False,
            "str_format": False,
            "async_or_generators": False,
            "dunder_identifiers": False,
        },
        "allowed_modules": sorted(SAFE_MODULES),
        "allowed_submodules": sorted(SAFE_SUBMODULES),
        "allowed_open_modes": sorted(_ALLOWED_OPEN_MODES),
        "ast_limits": {
            "max_ast_nodes": _MAX_AST_NODES,
            "max_ast_depth": _MAX_AST_DEPTH,
            "max_exponent": _MAX_EXPONENT,
            "max_shift": _MAX_SHIFT,
            "max_repeat": _MAX_REPEAT,
            "recursion_limit": _RECURSION_LIMIT,
            "int_max_str_digits": _INT_MAX_STR_DIGITS,
            "blocked_module_count": len(BLOCKED_MODULES),
            "blocked_call_count": len(BLOCKED_CALLS),
            "blocked_attribute_count": len(BLOCKED_ATTRIBUTES),
            "blocked_dynamic_attribute_calls": sorted(DYNAMIC_ATTRIBUTE_CALLS),
        },
        "resource_limits": {
            "default_timeout_seconds": config.default_timeout_seconds,
            "max_timeout_seconds": config.max_timeout_seconds,
            "max_code_bytes": config.max_code_bytes,
            "max_output_bytes": config.max_output_bytes,
            "max_memory_mb": config.max_memory_mb,
            "max_concurrent_executions": config.max_concurrent_executions,
        },
    }


def _format_failure_message(
    error_text: str | None,
    *,
    output: str,
    timed_out: bool,
) -> str:
    """Build an actionable error explanation for MCP tool callers."""
    lines = [error_text or "Sandbox execution failed."]
    if output:
        lines.append(f"\nPartial stdout before failure:\n{output}")

    err = error_text or ""
    if timed_out:
        lines.append(
            "\nHint: Reduce data volume, vectorize loops with numpy/pandas, "
            "or pass a smaller computation within max_timeout_seconds."
        )
    elif "SandboxValidationError" in err:
        lines.append(
            "\nHint: Only allowlisted pure-computation modules "
            "(math, statistics, decimal, fractions, datetime, json, re, collections, "
            "itertools, pandas, numpy) are permitted. Read quantiva://sandbox/policy "
            "or call validate_python_analysis to inspect rules."
        )
    return "\n".join(lines)


# ── MCP Server Factory ────────────────────────────────────────────────────────

def create_sandbox_mcp_server(config: SandboxMCPConfig | None = None) -> MCPServer:
    """Create and configure the Quantiva Python AST Sandbox :class:`MCPServer`."""
    cfg = config or SandboxMCPConfig()
    assert cfg.data_dir is not None

    base_sandbox = LocalPythonSandbox(
        data_dir=cfg.data_dir,
        timeout_seconds=cfg.default_timeout_seconds,
        max_code_bytes=cfg.max_code_bytes,
        max_output_bytes=cfg.max_output_bytes,
        max_memory_mb=cfg.max_memory_mb,
    )
    execution_semaphore = asyncio.Semaphore(cfg.max_concurrent_executions)

    server = MCPServer(
        name="quantiva-sandbox",
        instructions=(
            "Quantiva isolated Python AST Data Analyst sandbox. Use `execute_python_analysis` "
            "to perform deterministic math, statistics, pandas, and numpy calculations; "
            "always print final results to stdout. Inspect `quantiva://sandbox/policy` or call "
            "`validate_python_analysis` before running untrusted or complex scripts."
        ),
    )

    @server.tool(
        name="execute_python_analysis",
        title="Execute Sandboxed Python Analysis",
        description=(
            "Execute Python code inside Quantiva's AST-validated, OS-isolated Data Analyst "
            "sandbox (python -I worker under Win32 Job Object / POSIX rlimit bounds). "
            "Use this tool for deterministic mathematical, statistical, JSON, or tabular "
            "(pandas/numpy) calculations and print results to stdout via print(...). "
            f"Server limits: default timeout={cfg.default_timeout_seconds:g}s, "
            f"max timeout={cfg.max_timeout_seconds:g}s, max memory={cfg.max_memory_mb} MiB, "
            f"max code bytes={cfg.max_code_bytes}. "
            "Allowed modules: math, statistics, decimal, fractions, datetime, json, re, "
            "collections (+ collections.abc), itertools, pandas, numpy (+ numpy.fft, "
            "numpy.linalg, numpy.polynomial). Network access, OS/subprocess modules, "
            "filesystem writes (open(..., 'w'), df.to_csv, df.to_markdown), pd.read_*, "
            "str.format, classes, generators, async/await, and reflection are strictly blocked."
        ),
        annotations=ToolAnnotations(
            title="Execute Sandboxed Python Analysis",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def execute_python_analysis(
        code: Annotated[
            str,
            Field(
                description=(
                    "Self-contained Python 3 script respecting Quantiva AST policy. "
                    "Must emit desired output via print(...)."
                )
            ),
        ],
        timeout_seconds: Annotated[
            float | None,
            Field(
                default=None,
                description=(
                    "Optional wall-clock timeout in seconds (must be > 0 and within "
                    "server max_timeout_seconds)."
                ),
            ),
        ] = None,
    ) -> CallToolResult:
        """Validate AST safety and run *code* inside an isolated sandbox worker."""
        effective_timeout = cfg.default_timeout_seconds
        if timeout_seconds is not None:
            if (
                not isinstance(timeout_seconds, (int, float))
                or isinstance(timeout_seconds, bool)
                or not math.isfinite(float(timeout_seconds))
                or float(timeout_seconds) <= 0
                or float(timeout_seconds) > cfg.max_timeout_seconds
            ):
                msg = (
                    f"Invalid timeout_seconds={timeout_seconds!r}. "
                    f"Must be > 0 and <= {cfg.max_timeout_seconds:g} seconds."
                )
                return CallToolResult(
                    content=[TextContent(type="text", text=msg)],
                    structured_content={
                        "success": False,
                        "output": "",
                        "error": msg,
                        "timed_out": False,
                        "effective_timeout_seconds": None,
                    },
                    is_error=True,
                )
            effective_timeout = float(timeout_seconds)

        runner = (
            base_sandbox
            if effective_timeout == cfg.default_timeout_seconds
            else LocalPythonSandbox(
                data_dir=cfg.data_dir,
                timeout_seconds=effective_timeout,
                max_code_bytes=cfg.max_code_bytes,
                max_output_bytes=cfg.max_output_bytes,
                max_memory_mb=cfg.max_memory_mb,
            )
        )

        async with execution_semaphore:
            result = await runner.execute(code)

        if result.success:
            text_output = (
                result.output
                if result.output
                else "(Execution succeeded with no stdout output. Use print(...) to emit results.)"
            )
            return CallToolResult(
                content=[TextContent(type="text", text=text_output)],
                structured_content={
                    "success": True,
                    "output": result.output,
                    "error": None,
                    "timed_out": False,
                    "effective_timeout_seconds": effective_timeout,
                },
                is_error=False,
            )

        failure_text = _format_failure_message(
            result.error,
            output=result.output,
            timed_out=result.timed_out,
        )
        return CallToolResult(
            content=[TextContent(type="text", text=failure_text)],
            structured_content={
                "success": False,
                "output": result.output,
                "error": result.error,
                "timed_out": result.timed_out,
                "effective_timeout_seconds": effective_timeout,
            },
            is_error=True,
        )

    @server.tool(
        name="validate_python_analysis",
        title="Validate Python Code Against Sandbox AST Policy",
        description=(
            "Perform a fast, zero-execution static AST and byte-budget security check "
            "against Quantiva's _sandbox_worker AST rules without spawning a worker process. "
            "Returns valid=true if the script satisfies module allowlists, attribute/call "
            "blocks, AST node/depth budgets, and arithmetic bounds."
        ),
        annotations=ToolAnnotations(
            title="Validate Python Code Against Sandbox AST Policy",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def validate_python_analysis(
        code: Annotated[
            str,
            Field(description="Python source string to statically validate against AST rules."),
        ],
    ) -> CallToolResult:
        """Statically validate *code* without executing it."""
        code_bytes = len(code.encode("utf-8")) if isinstance(code, str) else 0
        try:
            base_sandbox.validate(code)
        except SandboxValidationError as exc:
            err = f"SandboxValidationError: {exc}"
            return CallToolResult(
                content=[TextContent(type="text", text=err)],
                structured_content={
                    "valid": False,
                    "error": err,
                    "code_bytes": code_bytes,
                    "max_code_bytes": cfg.max_code_bytes,
                },
                is_error=True,
            )

        ok_msg = (
            f"Valid: code passed Quantiva AST sandbox policy "
            f"({code_bytes}/{cfg.max_code_bytes} bytes)."
        )
        return CallToolResult(
            content=[TextContent(type="text", text=ok_msg)],
            structured_content={
                "valid": True,
                "error": None,
                "code_bytes": code_bytes,
                "max_code_bytes": cfg.max_code_bytes,
            },
            is_error=False,
        )

    @server.resource(
        "quantiva://sandbox/policy",
        name="sandbox_security_policy",
        title="Quantiva Python Sandbox AST & Resource Policy",
        description=(
            "JSON specification of allowlisted Python modules, AST complexity limits, "
            "blocked capabilities, and server memory/timeout ceilings."
        ),
        mime_type="application/json",
    )
    def read_sandbox_policy() -> str:
        """Return serialized sandbox policy JSON."""
        return json.dumps(build_sandbox_policy_manifest(cfg), indent=2, sort_keys=True)

    return server


# ── Pure ASGI Loopback & Token Security Middleware ────────────────────────────

async def _send_json_response(
    send: ASGISend,
    status_code: int,
    payload: dict[str, Any],
) -> None:
    """Emit a compact JSON HTTP response over raw ASGI send."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
        (b"cache-control", b"no-store"),
    ]
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


def _extract_bearer_or_quantiva_token(headers: list[tuple[bytes, bytes]]) -> str | None:
    """Extract ``X-Quantiva-Token`` or ``Authorization: Bearer <token>`` from ASGI headers."""
    for raw_name, raw_value in headers:
        if raw_name.lower() == b"x-quantiva-token":
            token = raw_value.decode("utf-8", errors="ignore").strip()
            if token:
                return token

    for raw_name, raw_value in headers:
        if raw_name.lower() == b"authorization":
            auth = raw_value.decode("utf-8", errors="ignore").strip()
            if len(auth) >= 7 and auth[:7].lower() == "bearer ":
                token = auth[7:].strip()
                if token:
                    return token
    return None


class _MCPTransportAuthASGIMiddleware:
    """Streaming-safe ASGI guard enforcing loopback, Host header, and token auth.

    Implemented as a raw ASGI wrapper (rather than Starlette ``BaseHTTPMiddleware``)
    so long-lived SSE event streams pass through without response buffering.
    """

    def __init__(self, app: ASGIApp, *, config: SandboxMCPConfig) -> None:
        self._app = app
        self._config = config

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        if scope.get("type") != "http":
            await self._app(scope, receive, send)
            return

        allow_tc = (
            self._config.allow_testclient
            if self._config.allow_testclient is not None
            else is_testclient_allowed()
        )
        allowed_clients = (
            _LOOPBACK_CLIENT_HOSTS | {"testclient"} if allow_tc else _LOOPBACK_CLIENT_HOSTS
        )

        client = scope.get("client")
        client_host = client[0] if isinstance(client, (tuple, list)) and client else None
        path = str(scope.get("path", ""))

        if not client_host or client_host not in allowed_clients:
            logger.warning("Rejected non-loopback MCP SSE request from %s %s", client_host, path)
            await _send_json_response(
                send,
                403,
                {"detail": "Only loopback connections are allowed."},
            )
            return

        raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or [])
        host_headers = [
            value.decode("latin-1")
            for name, value in raw_headers
            if name.lower() == b"host"
        ]
        if len(host_headers) != 1 or not is_valid_loopback_host_header(
            host_headers[0], allow_testclient=allow_tc
        ):
            logger.warning(
                "Rejected MCP SSE request with untrusted Host header %r from %s %s",
                host_headers,
                client_host,
                path,
            )
            await _send_json_response(
                send,
                403,
                {"detail": "Invalid or non-loopback Host header."},
            )
            return

        method = str(scope.get("method", "GET")).upper()
        if path == "/health" and method == "GET":
            await _send_json_response(
                send,
                200,
                {
                    "status": "ok",
                    "service": "quantiva-sandbox-mcp",
                    "transport": "sse",
                },
            )
            return

        if method == "OPTIONS":
            await self._app(scope, receive, send)
            return

        expected = resolve_mcp_auth_token(self._config.auth_token)
        allow_insecure = (
            self._config.allow_insecure_dev
            if self._config.allow_insecure_dev is not None
            else is_insecure_dev_allowed()
        )
        if not expected:
            if not allow_insecure:
                await _send_json_response(
                    send,
                    401,
                    {
                        "detail": (
                            "Missing or unconfigured QUANTIVA_MCP_TOKEN / "
                            "X-Quantiva-Token authentication."
                        )
                    },
                )
                return
        else:
            provided = _extract_bearer_or_quantiva_token(raw_headers)
            if not verify_ipc_token_value(provided, expected):
                await _send_json_response(
                    send,
                    401,
                    {"detail": "Missing or invalid X-Quantiva-Token or Bearer token."},
                )
                return

        await self._app(scope, receive, send)


def build_authenticated_sse_app(
    server: MCPServer,
    config: SandboxMCPConfig | None = None,
) -> ASGIApp:
    """Wrap ``server.sse_app(...)`` in loopback, DNS-rebinding, and token guards."""
    cfg = config or SandboxMCPConfig()
    validate_loopback_host(cfg.sse_host)

    allow_tc = (
        cfg.allow_testclient
        if cfg.allow_testclient is not None
        else is_testclient_allowed()
    )
    allowed_hosts = [
        "127.0.0.1:*",
        "localhost:*",
        "[::1]:*",
        "127.0.0.1",
        "localhost",
        "[::1]",
    ]
    if allow_tc:
        allowed_hosts.extend(["testserver", "testserver:*", "test", "test:*"])

    transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
        allowed_origins=[
            "http://127.0.0.1:*",
            "http://localhost:*",
            "http://[::1]:*",
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ],
    )
    inner_app = server.sse_app(
        sse_path="/sse",
        message_path="/messages/",
        max_request_body_size=262_144,
        transport_security=transport_security,
        host=cfg.sse_host,
    )
    return _MCPTransportAuthASGIMiddleware(inner_app, config=cfg)


# ── Logging & Server Runner ───────────────────────────────────────────────────

def configure_stderr_logging(level: int = logging.INFO) -> None:
    """Route all logging to ``sys.stderr`` so MCP ``stdio`` stdout stays pure."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, logging.StreamHandler) and handler.stream is sys.stdout:
            root.removeHandler(handler)

    if not any(
        isinstance(h, logging.StreamHandler) and h.stream is sys.stderr
        for h in root.handlers
    ):
        stderr_handler = logging.StreamHandler(sys.stderr)
        stderr_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        root.addHandler(stderr_handler)
    root.setLevel(level)


def run_mcp_server(
    transport: Literal["stdio", "sse"] = "stdio",
    config: SandboxMCPConfig | None = None,
    *,
    log_level: int | None = None,
) -> None:
    """Start the Quantiva Sandbox MCP Server over ``stdio`` or loopback ``sse``."""
    cfg = config or SandboxMCPConfig()
    effective_level = (
        log_level
        if log_level is not None
        else (logging.WARNING if transport == "stdio" else logging.INFO)
    )
    configure_stderr_logging(effective_level)

    server = create_sandbox_mcp_server(cfg)

    if transport == "stdio":
        logger.info("Starting Quantiva Sandbox MCP server (transport=stdio)")
        server.run(transport="stdio")
        return

    if transport == "sse":
        allow_insecure = (
            cfg.allow_insecure_dev
            if cfg.allow_insecure_dev is not None
            else is_insecure_dev_allowed()
        )
        if resolve_mcp_auth_token(cfg.auth_token) is None and not allow_insecure:
            raise RuntimeError(
                "QUANTIVA_MCP_TOKEN or QUANTIVA_IPC_TOKEN must be configured for SSE "
                "transport unless QUANTIVA_ALLOW_INSECURE_DEV=1 is explicitly enabled."
            )

        app = build_authenticated_sse_app(server, cfg)
        logger.info(
            "Starting Quantiva Sandbox MCP server (transport=sse, bind=%s:%d)",
            cfg.sse_host,
            cfg.sse_port,
        )
        uvicorn.Server(
            uvicorn.Config(
                app,
                host=cfg.sse_host,
                port=cfg.sse_port,
                log_level="info" if effective_level <= logging.INFO else "warning",
                access_log=False,
            )
        ).run()
        return

    raise ValueError(f"Unsupported transport {transport!r}; expected 'stdio' or 'sse'.")


__all__ = [
    "DEFAULT_SSE_HOST",
    "DEFAULT_SSE_PORT",
    "HARD_MAX_CODE_BYTES",
    "HARD_MAX_CONCURRENT_EXECUTIONS",
    "HARD_MAX_MEMORY_MB",
    "HARD_MAX_OUTPUT_BYTES",
    "HARD_MAX_TIMEOUT_SECONDS",
    "SandboxMCPConfig",
    "build_authenticated_sse_app",
    "build_sandbox_policy_manifest",
    "configure_stderr_logging",
    "create_sandbox_mcp_server",
    "resolve_mcp_auth_token",
    "run_mcp_server",
    "validate_loopback_host",
]
