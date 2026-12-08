"""AST-validated Python execution in an OS-constrained, killable subprocess.

Code is validated against an AST policy before spawn (and again inside the
isolated child worker), executed with restricted builtins/imports and a
scrubbed environment, constrained via Win32 Job Objects on Windows (or
``resource.setrlimit`` on POSIX), and killed after a wall-clock timeout.
"""
from __future__ import annotations

import asyncio
import ctypes
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from app.security._sandbox_worker import (
    BLOCKED_ATTRIBUTES,
    BLOCKED_CALLS,
    BLOCKED_MODULES,
    DYNAMIC_ATTRIBUTE_CALLS,
    SAFE_MODULES,
    SAFE_SUBMODULES,
    SandboxValidationError,
    validate_python_code,
)

DEFAULT_MAX_MEMORY_MB = 512

# ── Win32 Job Object Constants & Structures (Windows 10/11 isolation) ─────────

_JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9

_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100
_TH32CS_SNAPTHREAD = 0x00000004
_THREAD_SUSPEND_RESUME = 0x0002
_CREATE_SUSPENDED = 0x00000004
_CREATE_NO_WINDOW = 0x08000000

# Portable fixed-width aliases matching Win32 types (avoids importing
# ctypes.wintypes at top level, which raises ValueError on POSIX platforms).
_WIN_DWORD = ctypes.c_uint32
_WIN_LONG = ctypes.c_int32
_WIN_BOOL = ctypes.c_int32
_WIN_HANDLE = ctypes.c_void_p
_WIN_LPCWSTR = ctypes.c_wchar_p

_kernel32_dll: Any | None = None


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", _WIN_DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", _WIN_DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", _WIN_DWORD),
        ("SchedulingClass", _WIN_DWORD),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _THREADENTRY32(ctypes.Structure):
    _fields_ = [
        ("dwSize", _WIN_DWORD),
        ("cntUsage", _WIN_DWORD),
        ("th32ThreadID", _WIN_DWORD),
        ("th32OwnerProcessID", _WIN_DWORD),
        ("tpBasePri", _WIN_LONG),
        ("tpDeltaPri", _WIN_LONG),
        ("dwFlags", _WIN_DWORD),
    ]


def _raise_win_error(code: int | None = None) -> NoReturn:
    """Raise a Win32 error using the last Win32 error code when running on Windows."""
    if sys.platform != "win32":
        raise RuntimeError("_WindowsJobObject is only supported on Windows")
    err = ctypes.get_last_error() if code is None else code
    raise ctypes.WinError(err)


def _get_kernel32() -> Any:
    """Return lazily configured ctypes kernel32 handle on Windows."""
    if sys.platform != "win32":
        raise RuntimeError("_get_kernel32 is only supported on Windows")
    global _kernel32_dll
    if _kernel32_dll is not None:
        return _kernel32_dll

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, _WIN_LPCWSTR]
    k32.CreateJobObjectW.restype = _WIN_HANDLE

    k32.SetInformationJobObject.argtypes = [
        _WIN_HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        _WIN_DWORD,
    ]
    k32.SetInformationJobObject.restype = _WIN_BOOL

    k32.OpenProcess.argtypes = [_WIN_DWORD, _WIN_BOOL, _WIN_DWORD]
    k32.OpenProcess.restype = _WIN_HANDLE

    k32.AssignProcessToJobObject.argtypes = [_WIN_HANDLE, _WIN_HANDLE]
    k32.AssignProcessToJobObject.restype = _WIN_BOOL

    k32.CreateToolhelp32Snapshot.argtypes = [_WIN_DWORD, _WIN_DWORD]
    k32.CreateToolhelp32Snapshot.restype = _WIN_HANDLE

    k32.Thread32First.argtypes = [_WIN_HANDLE, ctypes.POINTER(_THREADENTRY32)]
    k32.Thread32First.restype = _WIN_BOOL

    k32.Thread32Next.argtypes = [_WIN_HANDLE, ctypes.POINTER(_THREADENTRY32)]
    k32.Thread32Next.restype = _WIN_BOOL

    k32.OpenThread.argtypes = [_WIN_DWORD, _WIN_BOOL, _WIN_DWORD]
    k32.OpenThread.restype = _WIN_HANDLE

    k32.ResumeThread.argtypes = [_WIN_HANDLE]
    k32.ResumeThread.restype = _WIN_DWORD

    k32.CloseHandle.argtypes = [_WIN_HANDLE]
    k32.CloseHandle.restype = _WIN_BOOL

    _kernel32_dll = k32
    return k32


class _WindowsJobObject:
    """Manages a Win32 Job Object with process-tree kill, process count, and RAM caps."""

    _k32: Any
    _handle: int | None

    def __init__(
        self,
        *,
        max_memory_bytes: int,
        active_process_limit: int = 1,
    ) -> None:
        if sys.platform != "win32":
            raise RuntimeError("_WindowsJobObject is only supported on Windows")
        if max_memory_bytes <= 0:
            raise ValueError("max_memory_bytes must be positive")
        if active_process_limit <= 0:
            raise ValueError("active_process_limit must be positive")

        self._k32 = _get_kernel32()
        handle = self._k32.CreateJobObjectW(None, None)
        if not handle:
            _raise_win_error()
        self._handle = int(handle)

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | _JOB_OBJECT_LIMIT_PROCESS_MEMORY
        )
        info.BasicLimitInformation.ActiveProcessLimit = int(active_process_limit)
        info.ProcessMemoryLimit = int(max_memory_bytes)

        ok = self._k32.SetInformationJobObject(
            self._handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            err = ctypes.get_last_error()
            self.close()
            _raise_win_error(err)

    @property
    def handle(self) -> int | None:
        return self._handle

    def assign_pid(self, pid: int) -> None:
        """Bind *pid* to this Job Object before child execution begins."""
        if not self._handle:
            raise RuntimeError("Job Object handle is closed")
        h_process = self._k32.OpenProcess(
            _PROCESS_SET_QUOTA | _PROCESS_TERMINATE,
            False,
            int(pid),
        )
        if not h_process:
            _raise_win_error()
        try:
            ok = self._k32.AssignProcessToJobObject(self._handle, h_process)
            if not ok:
                _raise_win_error()
        finally:
            self._k32.CloseHandle(h_process)

    def resume_pid(self, pid: int) -> None:
        """Resume all suspended threads belonging to *pid*."""
        snapshot = self._k32.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
        invalid_handle = _WIN_HANDLE(-1).value
        if not snapshot or snapshot == invalid_handle:
            _raise_win_error()
        try:
            entry = _THREADENTRY32()
            entry.dwSize = ctypes.sizeof(_THREADENTRY32)
            has_next = self._k32.Thread32First(snapshot, ctypes.byref(entry))
            target_pid = int(pid)
            while has_next:
                if entry.th32OwnerProcessID == target_pid:
                    h_thread = self._k32.OpenThread(
                        _THREAD_SUSPEND_RESUME,
                        False,
                        entry.th32ThreadID,
                    )
                    if h_thread:
                        try:
                            self._k32.ResumeThread(h_thread)
                        finally:
                            self._k32.CloseHandle(h_thread)
                has_next = self._k32.Thread32Next(snapshot, ctypes.byref(entry))
        finally:
            self._k32.CloseHandle(snapshot)

    def close(self) -> None:
        """Close the Job Object handle, terminating every process in the job."""
        handle = self._handle
        self._handle = None
        if handle:
            self._k32.CloseHandle(handle)

    def __enter__(self) -> _WindowsJobObject:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class SandboxResult:
    success: bool
    output: str = ""
    error: str | None = None
    timed_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "output": self.output,
            "error": self.error,
            "timed_out": self.timed_out,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


class LocalPythonSandbox:
    """Execute bounded calculations under Quantiva's local scratch directory."""

    def __init__(
        self,
        *,
        data_dir: Path | str | None = None,
        timeout_seconds: float = 15.0,
        max_code_bytes: int = 32_000,
        max_output_bytes: int = 65_536,
        max_memory_mb: int = DEFAULT_MAX_MEMORY_MB,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_memory_mb <= 0:
            raise ValueError("max_memory_mb must be positive")
        if data_dir is None:
            from app.config import settings

            data_dir = settings.QUANTIVA_DATA_DIR
        self.scratch_dir = Path(data_dir).resolve() / "sandbox_scratch"
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = float(timeout_seconds)
        self.max_code_bytes = int(max_code_bytes)
        self.max_output_bytes = int(max_output_bytes)
        self.max_memory_mb = int(max_memory_mb)
        self.max_memory_bytes = self.max_memory_mb * 1024 * 1024
        self._worker = Path(__file__).with_name("_sandbox_worker.py")

    def build_worker_command(self) -> list[str]:
        """Return the subprocess argv matching frozen PyInstaller vs dev Python."""
        if getattr(sys, "frozen", False):
            return [sys.executable, "--sandbox-worker"]
        return [sys.executable, "-I", str(self._worker)]

    @staticmethod
    def _effective_active_process_limit() -> int:
        """Return ActiveProcessLimit accounting for Windows venvlauncher wrapper processes.

        In frozen PyInstaller builds and standard Python installs a single process runs
        the worker (`ActiveProcessLimit = 1`). Under a Windows virtualenv launcher
        (`venvlauncher.exe`), the launcher stays resident while spawning its single
        underlying base `python.exe`, leaving zero spare spawn capacity (`2 - 2 = 0`).
        """
        if sys.platform != "win32" or getattr(sys, "frozen", False):
            return 1
        base_exe = getattr(sys, "_base_executable", sys.executable)
        if (
            sys.prefix != sys.base_prefix
            and os.path.normcase(os.path.realpath(sys.executable))
            != os.path.normcase(os.path.realpath(base_exe))
        ):
            return 2
        return 1

    def validate(self, code: str) -> None:
        if not isinstance(code, str) or not code.strip():
            raise SandboxValidationError("Code must be a non-empty string")
        if len(code.encode("utf-8")) > self.max_code_bytes:
            raise SandboxValidationError("Code exceeds the sandbox size limit")
        validate_python_code(code, self.scratch_dir)

    async def execute(self, code: str) -> SandboxResult:
        try:
            self.validate(code)
        except SandboxValidationError as exc:
            return SandboxResult(False, error=f"SandboxValidationError: {exc}")

        payload = json.dumps(
            {
                "code": code,
                "scratch_dir": str(self.scratch_dir),
                "max_output_bytes": self.max_output_bytes,
                "max_memory_bytes": self.max_memory_bytes,
                "timeout_seconds": self.timeout_seconds,
            }
        ).encode("utf-8")
        # Do not inherit API keys, credentials, proxy variables, PATH, HOME, or
        # any other parent process environment.  Worker is invoked by absolute
        # path and receives only deterministic interpreter controls.  Single-
        # threaded BLAS/OpenMP caps prevent virtual-memory arena explosion on
        # multi-core POSIX hosts under RLIMIT_AS.
        clean_env = {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONHASHSEED": "0",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
        if sys.platform == "win32" and os.environ.get("SYSTEMROOT"):
            clean_env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        cmd = self.build_worker_command()
        creationflags = 0
        job: _WindowsJobObject | None = None
        if sys.platform == "win32":
            creationflags = _CREATE_NO_WINDOW | _CREATE_SUSPENDED
            try:
                job = _WindowsJobObject(
                    max_memory_bytes=self.max_memory_bytes,
                    active_process_limit=self._effective_active_process_limit(),
                )
            except OSError as exc:
                return SandboxResult(False, error=f"Sandbox Job Object setup failed: {exc}")
        elif os.name == "nt":
            creationflags = _CREATE_NO_WINDOW

        subprocess_kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "cwd": str(self.scratch_dir),
            "env": clean_env,
        }
        if creationflags:
            subprocess_kwargs["creationflags"] = creationflags

        process = None
        try:
            try:
                process = await asyncio.create_subprocess_exec(
                    *cmd,
                    **subprocess_kwargs,
                )
            except OSError as exc:
                return SandboxResult(False, error=f"Sandbox process failed: {exc}")

            if job is not None:
                job.assign_pid(process.pid)
                job.resume_pid(process.pid)

            try:
                stdout, _stderr = await asyncio.wait_for(
                    process.communicate(payload),
                    timeout=self.timeout_seconds,
                )
            except TimeoutError:
                process.kill()
                await process.wait()
                return SandboxResult(
                    False,
                    error=(
                        "TimeoutError: execution exceeded "
                        f"{self.timeout_seconds:g} seconds"
                    ),
                    timed_out=True,
                )
        finally:
            if process is not None and process.returncode is None:
                try:
                    process.kill()
                    await process.wait()
                except ProcessLookupError:
                    pass
            if job is not None:
                job.close()

        if len(stdout) > self.max_output_bytes * 2:
            return SandboxResult(False, error="Sandbox output exceeded the size limit")
        try:
            result = json.loads(stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return SandboxResult(False, error="Sandbox returned an invalid result")
        return SandboxResult(
            success=bool(result.get("success")),
            output=str(result.get("output", "")),
            error=result.get("error"),
            timed_out=False,
        )

    async def run(self, code: str) -> SandboxResult:
        """Alias for :meth:`execute`."""
        return await self.execute(code)


__all__ = [
    "BLOCKED_ATTRIBUTES",
    "BLOCKED_CALLS",
    "BLOCKED_MODULES",
    "DEFAULT_MAX_MEMORY_MB",
    "DYNAMIC_ATTRIBUTE_CALLS",
    "SAFE_MODULES",
    "SAFE_SUBMODULES",
    "LocalPythonSandbox",
    "SandboxResult",
    "SandboxValidationError",
    "_WindowsJobObject",
    "validate_python_code",
]
