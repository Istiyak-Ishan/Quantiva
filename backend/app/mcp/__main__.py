"""CLI entrypoint for launching the Quantiva Hardened Python AST Sandbox MCP server.

Examples:
    # Stdio transport (for Claude Desktop / local MCP clients):
    python -m app.mcp --transport stdio

    # Loopback SSE transport (requires QUANTIVA_MCP_TOKEN or QUANTIVA_IPC_TOKEN):
    python -m app.mcp --transport sse --host 127.0.0.1 --port 8766
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from app.mcp.sandbox_server import (
    DEFAULT_SSE_HOST,
    DEFAULT_SSE_PORT,
    SandboxMCPConfig,
    run_mcp_server,
)
from app.security.sandbox import DEFAULT_MAX_MEMORY_MB


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.mcp",
        description=(
            "Quantiva Hardened Python AST Sandbox MCP Server. "
            "For SSE transport, set QUANTIVA_MCP_TOKEN or QUANTIVA_IPC_TOKEN in the "
            "environment (tokens are intentionally not accepted via CLI flags)."
        ),
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse"),
        default="stdio",
        help="MCP transport protocol to expose (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_SSE_HOST,
        help=(
            f"Loopback bind address for SSE transport (default: {DEFAULT_SSE_HOST}; "
            "non-loopback hosts such as 0.0.0.0 are rejected)."
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_SSE_PORT,
        help=f"Loopback TCP port for SSE transport (default: {DEFAULT_SSE_PORT}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Default per-execution wall-clock timeout in seconds (default: 15.0).",
    )
    parser.add_argument(
        "--max-timeout",
        type=float,
        default=30.0,
        help="Upper bound allowed for tool timeout_seconds overrides (default: 30.0).",
    )
    parser.add_argument(
        "--max-memory-mb",
        type=int,
        default=DEFAULT_MAX_MEMORY_MB,
        help=f"Per-worker OS memory limit in MiB (default: {DEFAULT_MAX_MEMORY_MB}).",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=4,
        help="Maximum concurrent sandbox worker processes (default: 4).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional QUANTIVA_DATA_DIR override for sandbox_scratch.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=None,
        help="Stderr log verbosity (defaults to WARNING for stdio, INFO for sse).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = SandboxMCPConfig(
        data_dir=args.data_dir,
        default_timeout_seconds=args.timeout,
        max_timeout_seconds=args.max_timeout,
        max_memory_mb=args.max_memory_mb,
        max_concurrent_executions=args.max_concurrent,
        sse_host=args.host,
        sse_port=args.port,
    )
    log_level = (
        getattr(logging, args.log_level)
        if args.log_level is not None
        else None
    )
    run_mcp_server(transport=args.transport, config=config, log_level=log_level)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        raise SystemExit(2) from exc
