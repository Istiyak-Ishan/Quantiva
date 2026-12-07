"""Security and packaging tests for Quantiva's local Python calculation sandbox."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from app.security._sandbox_worker import main as worker_main
from app.security.sandbox import (
    DEFAULT_MAX_MEMORY_MB,
    LocalPythonSandbox,
    SandboxValidationError,
    _WindowsJobObject,
    validate_python_code,
)

BACKEND_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "code",
    [
        'df.eval("1+1")',
        'pd.eval("1+1")',
        'df.query("a > 1")',
        "df.pipe(lambda x: x)",
        'df.to_pickle("out.pkl")',
        "df.to_json()",
        "df.to_html()",
        'df.to_hdf("out.h5", key="k")',
        'df.to_sql("tbl", None)',
        'pd.read_csv("x.csv")',
        'pd.read_parquet("x.parquet")',
        'pd.read_json("x.json")',
        'pd.read_excel("x.xlsx")',
        'pd.read_pickle("x.pkl")',
        'pd.read_sql("SELECT 1", None)',
        'pd.read_hdf("x.h5")',
        'pd.read_html("https://example.com")',
        'getattr(df, "eval")("1+1")',
        'getattr(pd, "read_csv")("x.csv")',
        'setattr(df, "eval", 1)',
        'delattr(df, "a")',
        'df.__getattribute__("eval")',
        '__getattribute__(df, "eval")',
        "from pandas import eval as p_eval",
        "from pandas import read_csv",
    ],
)
async def test_ast_validator_rejects_pandas_and_dynamic_attribute_bypasses(
    tmp_path: Path,
    code: str,
):
    """SEC-08: AST validator rejects pandas eval/query/pipe/IO sinks and getattr-style bypasses."""
    with pytest.raises(SandboxValidationError):
        validate_python_code(code, tmp_path)

    sandbox = LocalPythonSandbox(data_dir=tmp_path, timeout_seconds=5)
    result = await sandbox.execute(code)
    assert result.success is False
    assert "SandboxValidationError" in (result.error or "")


async def test_sandbox_executes_safe_pandas_and_numpy_aggregations_to_json(
    tmp_path: Path,
):
    """Safe pandas/numpy aggregations run cleanly under sandbox bounds and emit JSON."""
    sandbox = LocalPythonSandbox(
        data_dir=tmp_path,
        timeout_seconds=15,
        max_memory_mb=DEFAULT_MAX_MEMORY_MB,
    )
    code = """
import json
import numpy as np
import pandas as pd

df = pd.DataFrame({"region": ["east", "west", "east"], "amount": [12.5, 7.5, 10.0]})
summary = df.groupby("region")["amount"].sum().to_dict()
total = float(np.sum(df["amount"].to_numpy()))
print(json.dumps({"total": total, "summary": summary}, sort_keys=True))
"""
    result = await sandbox.execute(code)
    assert result.success is True, result.error
    parsed = json.loads(result.output)
    assert parsed == {"summary": {"east": 22.5, "west": 7.5}, "total": 30.0}


def test_command_builder_switches_between_dev_and_frozen_pyinstaller(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """PKG-02: Command builder uses [sys.executable, '--sandbox-worker'] when frozen."""
    sandbox = LocalPythonSandbox(data_dir=tmp_path)

    monkeypatch.delattr(sys, "frozen", raising=False)
    assert sandbox.build_worker_command() == [
        sys.executable,
        "-I",
        str(sandbox._worker),
    ]

    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert sandbox.build_worker_command() == [
        sys.executable,
        "-I",
        str(sandbox._worker),
    ]

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert sandbox.build_worker_command() == [sys.executable, "--sandbox-worker"]


def test_run_desktop_backend_sandbox_worker_dispatch_runs_without_fastapi(
    tmp_path: Path,
):
    """PKG-02: --sandbox-worker dispatches cleanly without --token or importing FastAPI/uvicorn."""
    import run_desktop_backend

    scratch = tmp_path / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    payload = {
        "code": "import math\nprint(math.factorial(5))",
        "scratch_dir": str(scratch),
        "max_output_bytes": 4096,
        "max_memory_bytes": 512 * 1024 * 1024,
        "timeout_seconds": 5.0,
    }

    # 1. Subprocess dispatch without --token or parent secrets (cwd=scratch),
    # verifying heavy server modules (fastapi / uvicorn) are never imported.
    clean_env = {"PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "0"}
    proc = subprocess.run(
        [sys.executable, str(BACKEND_ROOT / "run_desktop_backend.py"), "--sandbox-worker"],
        input=json.dumps(payload).encode("utf-8"),
        capture_output=True,
        cwd=str(scratch),
        env=clean_env,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    parsed = json.loads(proc.stdout.decode("utf-8"))
    assert parsed == {"success": True, "output": "120", "error": None}

    # Verify via clean subprocess check that --sandbox-worker skips fastapi/uvicorn imports
    import_check = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import io, json, sys; "
                "import run_desktop_backend as e; "
                "sys.stdin = type('S', (), {'buffer': io.BytesIO(json.dumps({'code':'print(1)','scratch_dir':'.'}).encode())})(); "
                "e._maybe_dispatch_sandbox_worker(['--sandbox-worker']); "
                "assert 'fastapi' not in sys.modules and 'uvicorn' not in sys.modules"
            ),
        ],
        capture_output=True,
        cwd=str(BACKEND_ROOT),
        timeout=15,
        check=False,
    )
    assert import_check.returncode == 0, import_check.stderr.decode("utf-8", errors="replace")

    # 2. Payload-file mode via entrypoint helper
    payload_file = tmp_path / "worker_payload.json"
    payload_file.write_text(
        json.dumps(
            {
                "code": "print(6 * 7)",
                "scratch_dir": str(scratch),
                "max_output_bytes": 4096,
            }
        ),
        encoding="utf-8",
    )

    from unittest.mock import patch
    import io

    stdout_buf = io.StringIO()
    with patch.object(sys, "stdout", stdout_buf):
        exit_code = run_desktop_backend._maybe_dispatch_sandbox_worker(
            ["--sandbox-worker", "--sandbox-payload-file", str(payload_file)]
        )
    assert exit_code == 0
    assert json.loads(stdout_buf.getvalue()) == {
        "success": True,
        "output": "42",
        "error": None,
    }


def test_worker_defense_in_depth_rejects_unvalidated_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Even if called directly, _sandbox_worker rejects unsafe AST payloads."""
    import io

    payload_bytes = json.dumps(
        {
            "code": 'import os\nprint(os.getcwd())',
            "scratch_dir": str(tmp_path),
            "max_output_bytes": 4096,
        }
    ).encode("utf-8")

    fake_stdin = type("FakeStdin", (), {"buffer": io.BytesIO(payload_bytes)})()
    fake_stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdin", fake_stdin)
    monkeypatch.setattr(sys, "stdout", fake_stdout)

    rc = worker_main([])
    assert rc == 0
    result = json.loads(fake_stdout.getvalue())
    assert result["success"] is False
    assert "SandboxValidationError" in (result["error"] or "")


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 Job Objects are Windows-only")
def test_windows_job_object_assigns_resumes_and_kills_on_close_without_leak(
    tmp_path: Path,
):
    """SEC-08: Win32 Job Object enforces ActiveProcessLimit=1 and kills process tree on close."""
    base_python = getattr(sys, "_base_executable", sys.executable)
    create_suspended = 0x00000004
    create_no_window = 0x08000000

    job = _WindowsJobObject(
        max_memory_bytes=512 * 1024 * 1024,
        active_process_limit=1,
    )
    assert isinstance(job.handle, int) and job.handle != 0

    proc = subprocess.Popen(
        [base_python, "-I", "-c", "import time; time.sleep(30)"],
        cwd=str(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=create_suspended | create_no_window,
    )
    try:
        job.assign_pid(proc.pid)
        job.resume_pid(proc.pid)
        # Child is still alive right after resume (30s sleep)
        assert proc.poll() is None

        # Closing Job Object triggers JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE immediately
        started_close = time.monotonic()
        job.close()
        assert job.handle is None
        job.close()  # idempotent close

        proc.wait(timeout=3)
        assert time.monotonic() - started_close < 3.0
    finally:
        job.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


@pytest.mark.parametrize(
    "code",
    [
        # Non-underscore generator/frame introspection escape
        "g = (x for x in (1,))\nprint(g.gi_frame.f_back.f_globals)",
        # C-level format string dunder traversal bypass
        'print("{0.__class__.__base__}".format(0))',
        'print("{a.__class__}".format_map({"a": 1}))',
        # Arbitrary internal submodule imports
        "import pandas.io.common as pio",
        "from pandas.io.common import get_handle",
        "import numpy.ctypeslib as clib",
        "import numpy.f2py",
        # Previously missed pandas/numpy filesystem writers & readers
        'df.to_markdown("out.md")',
        'df.to_string("out.txt")',
        'df.to_latex("out.tex")',
        'df.to_stata("out.dta")',
        'df.to_xml("out.xml")',
        'np.fromregex("secret.txt", r"(.*)", [("a", "U10")])',
        'arr.dump("out.pkl")',
        # open() aliasing, write modes, custom opener, and NTFS ADS
        'f = open\nf("data.txt")',
        'open("bomb.txt", "w")',
        'open(file="bomb.txt", mode="a")',
        'open("data.txt", opener=lambda p, f: 0)',
        'open("note.txt:ads")',
        # Disallowed class/async/yield/dunder-slot constructs
        "class Escape:\n    pass",
        "async def run():\n    return 1",
        "def gen():\n    yield 1",
        "import math as __builtins__",
        "def __del__():\n    pass",
        # Arithmetic & allocation DoS bombs
        "x = 10 ** 100000",
        "x = pow(10, 100000)",
        "x = 1 << 100000",
        'x = "A" * 1000000',
    ],
)
async def test_ast_validator_rejects_redteam_escapes_and_dos(
    tmp_path: Path,
    code: str,
):
    """Hardened AST policy blocks frame escapes, format traversal, IO sinks, and DoS bombs."""
    with pytest.raises(SandboxValidationError):
        validate_python_code(code, tmp_path)

    sandbox = LocalPythonSandbox(data_dir=tmp_path, timeout_seconds=5)
    result = await sandbox.execute(code)
    assert result.success is False
    assert "SandboxValidationError" in (result.error or "")


async def test_sandbox_aborts_stdout_flood_immediately(tmp_path: Path):
    """Incremental _BoundedStringIO aborts stdout floods instead of exhausting RAM."""
    sandbox = LocalPythonSandbox(
        data_dir=tmp_path,
        timeout_seconds=10,
        max_output_bytes=4096,
    )
    code = 'for i in range(10000):\n    print("X" * 1000)'
    started = time.monotonic()
    result = await sandbox.execute(code)
    elapsed = time.monotonic() - started
    assert result.success is False
    assert "Output limit exceeded" in (result.error or "")
    assert elapsed < 5.0

