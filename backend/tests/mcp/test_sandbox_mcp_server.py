"""Unit, security, SSE-auth, and stdio integration tests for Quantiva Sandbox MCP Server."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.mcp import (
    SandboxMCPConfig,
    build_authenticated_sse_app,
    create_sandbox_mcp_server,
    validate_loopback_host,
)
from app.security._sandbox_worker import SAFE_MODULES


def _make_config(tmp_path: Path, **overrides) -> SandboxMCPConfig:
    return SandboxMCPConfig(data_dir=tmp_path, **overrides)


@pytest.mark.asyncio
async def test_mcp_tool_and_resource_discovery(tmp_path: Path) -> None:
    server = create_sandbox_mcp_server(_make_config(tmp_path))

    tools = await server.list_tools()
    tool_map = {tool.name: tool for tool in tools}
    assert {"execute_python_analysis", "validate_python_analysis"} <= set(tool_map)

    exec_tool = tool_map["execute_python_analysis"]
    assert exec_tool.annotations is not None
    assert exec_tool.annotations.read_only_hint is True
    assert exec_tool.annotations.destructive_hint is False
    assert "math" in (exec_tool.description or "")

    resources = await server.list_resources()
    assert any(str(res.uri) == "quantiva://sandbox/policy" for res in resources)

    policy_contents = list(await server.read_resource("quantiva://sandbox/policy"))
    assert len(policy_contents) == 1
    assert policy_contents[0].mime_type == "application/json"
    policy = json.loads(policy_contents[0].content)
    assert set(policy["allowed_modules"]) == set(SAFE_MODULES)
    assert policy["isolation"]["network_access"] is False
    assert policy["ast_limits"]["max_ast_nodes"] > 0


@pytest.mark.asyncio
async def test_mcp_executes_safe_pandas_and_numpy_analysis(tmp_path: Path) -> None:
    server = create_sandbox_mcp_server(_make_config(tmp_path))
    code = "\n".join(
        [
            "import json",
            "import numpy as np",
            "import pandas as pd",
            "df = pd.DataFrame({'revenue': [120.0, 180.0, 200.0]})",
            "arr = np.array([1.0, 2.0, 3.0])",
            "print(json.dumps({'total': float(df['revenue'].sum()), 'dot': float(np.dot(arr, arr))}))",
        ]
    )
    result = await server.call_tool("execute_python_analysis", {"code": code})

    assert result.is_error is False
    assert result.structured_content is not None
    assert result.structured_content["success"] is True
    assert result.structured_content["timed_out"] is False
    parsed = json.loads(result.structured_content["output"])
    assert parsed == {"total": 500.0, "dot": 14.0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "malicious_code",
    [
        "import os\nprint(os.listdir('.'))",
        "import subprocess\nprint(subprocess.run(['whoami']))",
        "print((x for x in (1,)).gi_frame.f_back.f_globals)",
        "print('{0.__class__.__mro__}'.format(0))",
        "import pandas as pd\npd.DataFrame({'a': [1]}).to_markdown('leak.md')",
        "f = open('escape.txt', 'w')\nf.write('x')",
        "print(10 ** 100000)",
        "class Exploit:\n    pass",
        "import numpy.ctypeslib\nprint(numpy.ctypeslib)",
    ],
)
async def test_mcp_enforces_sandbox_worker_ast_policy(
    tmp_path: Path,
    malicious_code: str,
) -> None:
    server = create_sandbox_mcp_server(_make_config(tmp_path))

    val_result = await server.call_tool(
        "validate_python_analysis",
        {"code": malicious_code},
    )
    assert val_result.is_error is True
    assert val_result.structured_content is not None
    assert val_result.structured_content["valid"] is False
    assert "SandboxValidationError" in str(val_result.structured_content["error"])

    exec_result = await server.call_tool(
        "execute_python_analysis",
        {"code": malicious_code},
    )
    assert exec_result.is_error is True
    assert exec_result.structured_content is not None
    assert exec_result.structured_content["success"] is False
    assert "SandboxValidationError" in str(exec_result.structured_content["error"])


@pytest.mark.asyncio
async def test_mcp_enforces_timeout_bounds_and_kills_infinite_loop(
    tmp_path: Path,
) -> None:
    server = create_sandbox_mcp_server(
        _make_config(tmp_path, default_timeout_seconds=1.0, max_timeout_seconds=2.0)
    )

    bad_ceiling = await server.call_tool(
        "execute_python_analysis",
        {"code": "print(1)", "timeout_seconds": 999.0},
    )
    assert bad_ceiling.is_error is True
    assert bad_ceiling.structured_content is not None
    assert bad_ceiling.structured_content["success"] is False
    assert "<= 2" in str(bad_ceiling.structured_content["error"])

    bad_nonpositive = await server.call_tool(
        "execute_python_analysis",
        {"code": "print(1)", "timeout_seconds": 0},
    )
    assert bad_nonpositive.is_error is True

    loop_result = await server.call_tool(
        "execute_python_analysis",
        {"code": "while True:\n    pass", "timeout_seconds": 0.4},
    )
    assert loop_result.is_error is True
    assert loop_result.structured_content is not None
    assert loop_result.structured_content["timed_out"] is True
    assert "TimeoutError" in str(loop_result.structured_content["error"])


def test_mcp_rejects_non_loopback_bind_hosts(tmp_path: Path) -> None:
    assert validate_loopback_host("127.0.0.1") == "127.0.0.1"
    assert validate_loopback_host("localhost") == "localhost"
    assert validate_loopback_host("[::1]") == "::1"

    for bad_host in ("0.0.0.0", "192.168.1.10", "::", "example.com"):
        with pytest.raises(ValueError, match="non-loopback"):
            validate_loopback_host(bad_host)
        with pytest.raises(ValueError, match="non-loopback"):
            _make_config(tmp_path, sse_host=bad_host)


@pytest.mark.asyncio
async def test_mcp_sse_app_requires_loopback_and_constant_time_token(
    tmp_path: Path,
) -> None:
    cfg = _make_config(
        tmp_path,
        auth_token="quantiva-mcp-secret-token",
        allow_insecure_dev=False,
    )
    server = create_sandbox_mcp_server(cfg)
    app = build_authenticated_sse_app(server, cfg)

    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 51234))
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://127.0.0.1:8766",
    ) as client:
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        unauth_sse = await client.get("/sse")
        assert unauth_sse.status_code == 401

        unauth_msg = await client.post("/messages/", json={"jsonrpc": "2.0"})
        assert unauth_msg.status_code == 401

        bad_token_msg = await client.post(
            "/messages/",
            headers={"X-Quantiva-Token": "wrong-token"},
            json={"jsonrpc": "2.0"},
        )
        assert bad_token_msg.status_code == 401

        bad_host_resp = await client.get(
            "/health",
            headers={"Host": "evil.example.com:8766"},
        )
        assert bad_host_resp.status_code == 403

        # Valid X-Quantiva-Token passes auth and reaches the MCP SSE message handler
        # (which returns 400 because no session_id query param was supplied).
        auth_header_resp = await client.post(
            "/messages/",
            headers={"X-Quantiva-Token": "quantiva-mcp-secret-token"},
            json={"jsonrpc": "2.0"},
        )
        assert auth_header_resp.status_code == 400

        bearer_resp = await client.post(
            "/messages/",
            headers={"Authorization": "Bearer quantiva-mcp-secret-token"},
            json={"jsonrpc": "2.0"},
        )
        assert bearer_resp.status_code == 400


@pytest.mark.asyncio
async def test_mcp_stdio_end_to_end_handshake_and_execution(tmp_path: Path) -> None:
    backend_dir = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["QUANTIVA_DATA_DIR"] = str(tmp_path)

    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "app.mcp",
            "--transport",
            "stdio",
            "--data-dir",
            str(tmp_path),
            "--log-level",
            "ERROR",
        ],
        env=env,
        cwd=str(backend_dir),
    )

    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_result = await session.initialize()
            assert init_result.server_info.name == "quantiva-sandbox"

            tools_result = await session.list_tools()
            assert {t.name for t in tools_result.tools} >= {
                "execute_python_analysis",
                "validate_python_analysis",
            }

            ok_call = await session.call_tool(
                "execute_python_analysis",
                {"code": "import math\nprint(math.factorial(6))"},
            )
            assert ok_call.is_error is False
            assert ok_call.content[0].text == "720"

            blocked_call = await session.call_tool(
                "execute_python_analysis",
                {"code": "import subprocess\nprint(1)"},
            )
            assert blocked_call.is_error is True
            assert "SandboxValidationError" in blocked_call.content[0].text
