"""Isolated child process and shared AST policy for :mod:`app.security.sandbox`.

Important: this module must remain strictly free of internal ``app.*`` imports
so it can execute under ``python -I _sandbox_worker.py`` (isolated dev mode)
as well as via ``quantiva-backend.exe --sandbox-worker`` (PyInstaller frozen mode).
"""
from __future__ import annotations

import ast
import builtins
import contextlib
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

SAFE_MODULES = frozenset(
    {
        "math",
        "statistics",
        "decimal",
        "fractions",
        "datetime",
        "json",
        "re",
        "collections",
        "itertools",
        "pandas",
        "numpy",
    }
)

# Strictly allowlisted numeric/typing submodules; blocks internal IO/FFI/eval
# submodules such as pandas.io.common, pandas.core.computation, numpy.ctypeslib,
# numpy.lib.npyio, numpy.f2py, and numpy.testing.
SAFE_SUBMODULES = frozenset(
    {
        "collections.abc",
        "numpy.fft",
        "numpy.linalg",
        "numpy.polynomial",
    }
)

BLOCKED_MODULES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "http",
        "urllib",
        "requests",
        "httpx",
        "pathlib",
        "ctypes",
        "winreg",
        "multiprocessing",
        "threading",
        "importlib",
        "inspect",
        "builtins",
        "io",
        "pickle",
        "shelve",
        "marshal",
        "tempfile",
        "glob",
        "signal",
        "gc",
        "code",
        "codeop",
        "runpy",
        "pkgutil",
        "zipimport",
        "posix",
        "nt",
    }
)

DYNAMIC_ATTRIBUTE_CALLS = frozenset(
    {
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
    }
)

BLOCKED_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "format",
        "type",
        "object",
        "super",
        "memoryview",
        "classmethod",
        "staticmethod",
        "property",
        "help",
        "exit",
        "quit",
        *DYNAMIC_ATTRIBUTE_CALLS,
    }
)

BLOCKED_ATTRIBUTES = frozenset(
    {
        # Process / OS / network operations
        "system",
        "popen",
        "spawn",
        "fork",
        "kill",
        "remove",
        "unlink",
        "rmdir",
        "rmtree",
        "chmod",
        "chown",
        "connect",
        "request",
        "urlopen",
        "open",
        # Non-underscore frame / generator / coroutine / traceback / code introspection
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "ag_await",
        "f_builtins",
        "f_globals",
        "f_locals",
        "f_back",
        "f_code",
        "f_trace",
        "tb_frame",
        "tb_next",
        "cell_contents",
        "co_code",
        "co_consts",
        "co_names",
        "co_varnames",
        "func_globals",
        "func_code",
        "im_func",
        "im_self",
        "mro",
        "subclasses",
        # C-level format string attribute traversal bypasses
        "format",
        "format_map",
        # Pandas expression execution / arbitrary callable piping
        "eval",
        "query",
        "pipe",
        # Pandas / numpy readers, writers, and serializers (host filesystem sinks)
        "read_csv",
        "read_excel",
        "read_pickle",
        "read_parquet",
        "read_feather",
        "read_fwf",
        "read_gbq",
        "read_hdf",
        "read_html",
        "read_json",
        "read_orc",
        "read_sas",
        "read_spss",
        "read_sql",
        "read_sql_query",
        "read_sql_table",
        "read_stata",
        "read_table",
        "read_xml",
        "read_clipboard",
        "to_csv",
        "to_excel",
        "to_pickle",
        "to_json",
        "to_html",
        "to_hdf",
        "to_sql",
        "to_parquet",
        "to_feather",
        "to_stata",
        "to_xml",
        "to_orc",
        "to_gbq",
        "to_latex",
        "to_markdown",
        "to_string",
        "to_clipboard",
        "tofile",
        "excelwriter",
        "hdfstore",
        "styler",
        # Low-level array / file / reflection / C-FFI sinks
        "load",
        "loadtxt",
        "save",
        "savetxt",
        "savez",
        "savez_compressed",
        "dump",
        "genfromtxt",
        "fromfile",
        "fromregex",
        "ndfromtxt",
        "mafromtxt",
        "recfromtxt",
        "recfromcsv",
        "datasource",
        "memmap",
        "ctypes",
        "ctypeslib",
        "load_library",
        "f2py",
        "distutils",
        "excelfile",
        "io",
        "testing",
        "get_include",
        "show_config",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
    }
)

_MAX_PAYLOAD_BYTES = 262_144
_MAX_AST_NODES = 2_000
_MAX_AST_DEPTH = 40
_MAX_EXPONENT = 1_000
_MAX_SHIFT = 1_024
_MAX_REPEAT = 100_000
_ALLOWED_OPEN_MODES = frozenset({"r", "rt", "rb"})


class SandboxValidationError(ValueError):
    """Raised when code violates the sandbox AST policy."""


def _is_allowed_module_path(module_path: str) -> bool:
    """Return True only for explicitly allowlisted top-level or numeric submodules."""
    normalized = module_path.strip()
    if not normalized or normalized.startswith(".") or ".." in normalized:
        return False
    parts = normalized.split(".")
    if any(not part or part.startswith("_") for part in parts):
        return False
    if len(parts) == 1:
        return parts[0] in SAFE_MODULES and parts[0] not in BLOCKED_MODULES
    return normalized in SAFE_SUBMODULES


def _constant_int(node: ast.AST) -> int | None:
    """Extract an integer literal (including unary +/-) when statically known."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _constant_int(node.operand)
        if inner is not None:
            return inner if isinstance(node.op, ast.UAdd) else -inner
    return None


def _validate_identifier(
    validator: "_SandboxASTValidator",
    node: ast.AST,
    ident: str | None,
    *,
    kind: str,
) -> None:
    if not ident:
        return
    if ident.startswith("__") or ident in BLOCKED_CALLS:
        validator.fail(node, f"{kind} '{ident}' is not allowed")


class _SandboxASTValidator(ast.NodeVisitor):
    def __init__(self, scratch_dir: Path) -> None:
        self.scratch_dir = scratch_dir.resolve()
        self._node_count = 0
        self._depth = 0
        self._open_call_func_ids: set[int] = set()

    def fail(self, node: ast.AST, message: str) -> NoReturn:
        line = getattr(node, "lineno", "?")
        raise SandboxValidationError(f"{message} (line {line})")

    def visit(self, node: ast.AST) -> None:
        self._node_count += 1
        if self._node_count > _MAX_AST_NODES:
            self.fail(node, f"Code exceeds maximum AST complexity ({_MAX_AST_NODES} nodes)")
        self._depth += 1
        if self._depth > _MAX_AST_DEPTH:
            self.fail(node, f"Code exceeds maximum AST nesting depth ({_MAX_AST_DEPTH})")
        try:
            super().visit(node)
        finally:
            self._depth -= 1

    # ── Disallowed control/scope constructs ──────────────────────────────────

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.fail(node, "Class definitions are not allowed in the sandbox")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.fail(node, "Async function definitions are not allowed in the sandbox")

    def visit_Await(self, node: ast.Await) -> None:
        self.fail(node, "Await expressions are not allowed in the sandbox")

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.fail(node, "Async loops are not allowed in the sandbox")

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.fail(node, "Async context managers are not allowed in the sandbox")

    def visit_Yield(self, node: ast.Yield) -> None:
        self.fail(node, "Generator yield statements are not allowed in the sandbox")

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        self.fail(node, "Generator yield-from statements are not allowed in the sandbox")

    def visit_Global(self, node: ast.Global) -> None:
        self.fail(node, "global statements are not allowed in the sandbox")

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.fail(node, "nonlocal statements are not allowed in the sandbox")

    def visit_Delete(self, node: ast.Delete) -> None:
        self.fail(node, "del statements are not allowed in the sandbox")

    # ── Imports & identifier slots ───────────────────────────────────────────

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if not _is_allowed_module_path(alias.name):
                self.fail(node, f"Import of '{alias.name}' is not allowed")
            _validate_identifier(self, node, alias.asname, kind="Import alias")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module_name = node.module or ""
        if node.level or not _is_allowed_module_path(module_name):
            self.fail(node, f"Import from '{module_name or 'relative module'}' is not allowed")
        if any(alias.name == "*" for alias in node.names):
            self.fail(node, "Wildcard imports are not allowed")
        for alias in node.names:
            lowered = alias.name.lower()
            if (
                lowered in BLOCKED_ATTRIBUTES
                or alias.name in BLOCKED_CALLS
                or alias.name.startswith("_")
            ):
                self.fail(node, f"Import of '{alias.name}' is not allowed")
            _validate_identifier(self, node, alias.asname, kind="Import alias")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        _validate_identifier(self, node, node.name, kind="Function name")
        if node.decorator_list:
            self.fail(node, "Function decorators are not allowed in the sandbox")
        self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> None:
        _validate_identifier(self, node, node.arg, kind="Parameter name")
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        _validate_identifier(self, node, node.name, kind="Exception alias")
        self.generic_visit(node)

    def visit_keyword(self, node: ast.keyword) -> None:
        if node.arg is not None and node.arg.startswith("__"):
            self.fail(node, f"Keyword argument '{node.arg}' is not allowed")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("__") or node.id in BLOCKED_CALLS:
            self.fail(node, f"Name '{node.id}' is not allowed")
        if node.id == "open" and id(node) not in self._open_call_func_ids:
            self.fail(node, "Aliasing or reassigning 'open' is not allowed")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        attribute = node.attr.lower()
        if attribute.startswith("_") or attribute in BLOCKED_ATTRIBUTES:
            self.fail(node, f"Attribute '{node.attr}' is not allowed")
        self.generic_visit(node)

    # ── Arithmetic / allocation DoS guards ───────────────────────────────────

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.Pow):
            exponent = _constant_int(node.right)
            if exponent is not None and abs(exponent) > _MAX_EXPONENT:
                self.fail(node, f"Exponent {exponent} exceeds sandbox limit ({_MAX_EXPONENT})")
        elif isinstance(node.op, ast.LShift):
            shift = _constant_int(node.right)
            if shift is not None and (shift < 0 or shift > _MAX_SHIFT):
                self.fail(node, f"Bit shift {shift} exceeds sandbox limit ({_MAX_SHIFT})")
        elif isinstance(node.op, ast.Mult):
            left_const = node.left
            right_const = node.right
            for seq_node, mult_node in ((left_const, right_const), (right_const, left_const)):
                factor = _constant_int(mult_node)
                if factor is not None and factor > _MAX_REPEAT and isinstance(
                    seq_node, (ast.Constant, ast.List, ast.Tuple)
                ):
                    if not (
                        isinstance(seq_node, ast.Constant)
                        and isinstance(seq_node.value, (int, float, complex))
                    ):
                        self.fail(
                            node,
                            f"Sequence repetition factor {factor} exceeds sandbox limit ({_MAX_REPEAT})",
                        )
        self.generic_visit(node)

    # ── Call validation ──────────────────────────────────────────────────────

    def visit_Call(self, node: ast.Call) -> None:
        func_name: str | None = None
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            func_name = node.func.attr

        if func_name is not None:
            if func_name in DYNAMIC_ATTRIBUTE_CALLS or func_name.lower() in DYNAMIC_ATTRIBUTE_CALLS:
                self._validate_dynamic_attr_call(node, func_name)
                self.fail(node, f"Dynamic attribute access via '{func_name}' is not allowed")
            if isinstance(node.func, ast.Name) and func_name in BLOCKED_CALLS:
                self.fail(node, f"Call to '{func_name}' is not allowed")
            if isinstance(node.func, ast.Name) and func_name == "open":
                self._open_call_func_ids.add(id(node.func))
                self._validate_open(node)
            if isinstance(node.func, ast.Name) and func_name == "pow":
                self._validate_pow(node)

        self.generic_visit(node)

    def _validate_pow(self, node: ast.Call) -> None:
        if len(node.args) >= 2 and len(node.args) < 3 and not any(kw.arg == "mod" for kw in node.keywords):
            exponent = _constant_int(node.args[1])
            if exponent is not None and abs(exponent) > _MAX_EXPONENT:
                self.fail(node, f"pow() exponent {exponent} exceeds sandbox limit ({_MAX_EXPONENT})")

    def _validate_dynamic_attr_call(self, node: ast.Call, func_name: str) -> None:
        candidates: list[ast.AST] = list(node.args[1:])
        candidates.extend(kw.value for kw in node.keywords if kw.arg in ("name", "attr", None))
        for arg in candidates:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                attr_name = arg.value.lower()
                if attr_name.startswith("_") or attr_name in BLOCKED_ATTRIBUTES:
                    self.fail(
                        node,
                        f"Dynamic attribute access to '{arg.value}' via '{func_name}' is not allowed",
                    )

    def _validate_open(self, node: ast.Call) -> None:
        # Reject custom opener callables and **kwargs unpacking.
        path_node: ast.AST | None = node.args[0] if node.args else None
        mode_node: ast.AST | None = node.args[1] if len(node.args) >= 2 else None
        for kw in node.keywords:
            if kw.arg is None:
                self.fail(node, "open() does not allow **kwargs unpacking in the sandbox")
            if kw.arg == "opener":
                self.fail(node, "open() opener argument is not allowed")
            if kw.arg == "file":
                path_node = kw.value
            elif kw.arg == "mode":
                mode_node = kw.value

        if path_node is None:
            self.fail(node, "open() requires a scratch-directory path")

        if isinstance(mode_node, ast.Constant):
            if not isinstance(mode_node.value, str) or mode_node.value not in _ALLOWED_OPEN_MODES:
                self.fail(node, "open() is restricted to read-only modes ('r', 'rt', 'rb')")

        if isinstance(path_node, ast.Constant):
            if not isinstance(path_node.value, str):
                self.fail(node, "open() path must be a string inside the scratch directory")
            raw_path = path_node.value
            # Reject Windows Alternate Data Streams (e.g., file.txt:stream)
            tail_without_drive = raw_path[2:] if len(raw_path) >= 2 and raw_path[1] == ":" else raw_path
            if ":" in tail_without_drive:
                self.fail(node, "open() alternate data streams are not allowed")
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                candidate = self.scratch_dir / candidate
            try:
                candidate.resolve().relative_to(self.scratch_dir)
            except ValueError:
                self.fail(node, "open() may only access the sandbox scratch directory")


def validate_python_code(code: str, scratch_dir: Path) -> None:
    """Parse and validate code without executing it."""
    if not isinstance(code, str):
        raise SandboxValidationError("Code must be a string")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxValidationError(f"Invalid Python syntax: {exc.msg}") from exc
    except RecursionError as exc:
        raise SandboxValidationError("Code nesting exceeds parser recursion limit") from exc
    _SandboxASTValidator(scratch_dir).visit(tree)


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    module_name = str(name)
    if level or not _is_allowed_module_path(module_name):
        raise ImportError(f"Import of '{module_name}' is not allowed")
    for item in fromlist or ():
        item_str = str(item)
        if (
            item_str == "*"
            or item_str.startswith("_")
            or item_str.lower() in BLOCKED_ATTRIBUTES
            or item_str in BLOCKED_CALLS
        ):
            raise ImportError(f"Import of '{item_str}' from '{module_name}' is not allowed")
    return builtins.__import__(module_name, globals, locals, fromlist, level)


def _safe_pow(base, exp, mod=None):
    if mod is None and isinstance(exp, (int, float)) and not isinstance(exp, bool):
        if abs(exp) > _MAX_EXPONENT:
            raise ValueError(f"Exponent {exp} exceeds sandbox limit ({_MAX_EXPONENT})")
    return builtins.pow(base, exp) if mod is None else builtins.pow(base, exp, mod)


def _safe_open_factory(scratch_dir: Path):
    scratch_dir = scratch_dir.resolve()

    def safe_open(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
        if not isinstance(file, str) or not file.strip():
            raise PermissionError("open() requires a string path inside the sandbox scratch directory")
        if not isinstance(mode, str) or mode not in _ALLOWED_OPEN_MODES:
            raise PermissionError("open() is restricted to read-only modes ('r', 'rt', 'rb')")
        tail_without_drive = file[2:] if len(file) >= 2 and file[1] == ":" else file
        if ":" in tail_without_drive:
            raise PermissionError("open() alternate data streams are not allowed")

        candidate = Path(file)
        if not candidate.is_absolute():
            candidate = scratch_dir / candidate
        if candidate.is_symlink():
            raise PermissionError("open() refuses symbolic links")
        resolved = candidate.resolve()
        try:
            resolved.relative_to(scratch_dir)
        except ValueError as exc:
            raise PermissionError(
                "open() may only access the sandbox scratch directory"
            ) from exc
        return builtins.open(
            resolved,
            mode=mode,
            buffering=buffering,
            encoding=encoding,
            errors=errors,
            newline=newline,
        )

    return safe_open


class _BoundedStringIO(io.TextIOBase):
    """Incremental stdout sink that aborts immediately when max_bytes is exceeded."""

    def __init__(self, max_bytes: int) -> None:
        self._max_bytes = max(1, int(max_bytes))
        self._chunks: list[str] = []
        self._size = 0

    def write(self, s: str) -> int:
        if not isinstance(s, str):
            s = str(s)
        encoded_len = len(s.encode("utf-8"))
        if self._size + encoded_len > self._max_bytes:
            raise ValueError("Output limit exceeded")
        self._chunks.append(s)
        self._size += encoded_len
        return len(s)

    def getvalue(self) -> str:
        return "".join(self._chunks)


def _safe_builtins(scratch_dir: Path):
    allowed_names = (
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "filter",
        "float",
        "frozenset",
        "int",
        "isinstance",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "print",
        "range",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
        "Exception",
        "ValueError",
        "TypeError",
        "ArithmeticError",
    )
    values = {name: getattr(builtins, name) for name in allowed_names}
    values["pow"] = _safe_pow
    values["__import__"] = _safe_import
    values["open"] = _safe_open_factory(scratch_dir)
    return values


def _parse_payload_file_arg(argv: Sequence[str] | None) -> Path | None:
    """Extract optional --sandbox-payload-file / --payload-file path from worker CLI args."""
    args = list(sys.argv[1:] if argv is None else argv)
    idx = 0
    while idx < len(args):
        token = args[idx]
        if token in ("--sandbox-payload-file", "--payload-file") and idx + 1 < len(args):
            return Path(args[idx + 1]).expanduser().resolve()
        for prefix in ("--sandbox-payload-file=", "--payload-file="):
            if token.startswith(prefix):
                return Path(token[len(prefix) :]).expanduser().resolve()
        idx += 1
    return None


def _read_payload_bytes(argv: Sequence[str] | None = None) -> bytes:
    """Read raw UTF-8 JSON payload from optional payload file or stdin."""
    payload_file = _parse_payload_file_arg(argv)
    if payload_file is not None:
        data = payload_file.read_bytes()
        if len(data) > _MAX_PAYLOAD_BYTES:
            raise ValueError("Sandbox payload exceeded maximum allowed byte length")
        return data
    return sys.stdin.buffer.read(_MAX_PAYLOAD_BYTES)


def _apply_posix_limits(max_memory_bytes: int | None, timeout_seconds: float | None) -> None:
    """Apply OS-level heap, address space, and CPU limits gracefully on POSIX platforms."""
    if sys.platform == "win32":
        return
    try:
        import resource
    except ImportError:
        return

    if max_memory_bytes and max_memory_bytes > 0:
        # Cap private heap/anonymous data allocations at the exact configured limit.
        if hasattr(resource, "RLIMIT_DATA"):
            try:
                soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
                limit = int(max_memory_bytes)
                if hard != resource.RLIM_INFINITY:
                    limit = min(limit, hard)
                target_soft = limit if soft == resource.RLIM_INFINITY else min(soft, limit)
                resource.setrlimit(resource.RLIMIT_DATA, (target_soft, limit))
            except (ValueError, OSError):
                pass

        # Cap total virtual address space with headroom for shared C extensions
        # (numpy/pandas/OpenBLAS .so mappings) so safe imports do not fail with
        # spurious MemoryError while virtual-memory bombs remain blocked.
        if hasattr(resource, "RLIMIT_AS"):
            try:
                soft, hard = resource.getrlimit(resource.RLIMIT_AS)
                as_limit = max(int(max_memory_bytes) * 2, 1024 * 1024 * 1024)
                if hard != resource.RLIM_INFINITY:
                    as_limit = min(as_limit, hard)
                target_soft = as_limit if soft == resource.RLIM_INFINITY else min(soft, as_limit)
                resource.setrlimit(resource.RLIMIT_AS, (target_soft, as_limit))
            except (ValueError, OSError):
                pass

    if timeout_seconds and timeout_seconds > 0 and hasattr(resource, "RLIMIT_CPU"):
        try:
            _, hard_cpu = resource.getrlimit(resource.RLIMIT_CPU)
            cpu_limit = max(1, int(timeout_seconds) + 1)
            if hard_cpu != resource.RLIM_INFINITY:
                cpu_limit = min(cpu_limit, hard_cpu)
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
        except (ValueError, OSError):
            pass


def main(argv: Sequence[str] | None = None) -> int:
    try:
        raw_payload = _read_payload_bytes(argv)
        payload = json.loads(raw_payload.decode("utf-8"))
        code = str(payload["code"])
        scratch_dir = Path(payload["scratch_dir"]).resolve()
        max_output = int(payload.get("max_output_bytes", 65_536))
        max_memory_bytes = payload.get("max_memory_bytes")
        timeout_seconds = payload.get("timeout_seconds")

        # Defense-in-depth AST check inside the isolated child worker as well.
        validate_python_code(code, scratch_dir)
        _apply_posix_limits(
            int(max_memory_bytes) if max_memory_bytes is not None else None,
            float(timeout_seconds) if timeout_seconds is not None else None,
        )
        if hasattr(sys, "set_int_max_str_digits"):
            sys.set_int_max_str_digits(4300)
        sys.setrecursionlimit(300)

        namespace = {"__builtins__": _safe_builtins(scratch_dir)}
        collector = _BoundedStringIO(max_output)
        with contextlib.redirect_stdout(collector):
            exec(compile(code, "<quantiva-sandbox>", "exec"), namespace, namespace)
        output = collector.getvalue()
        result = {"success": True, "output": output.strip(), "error": None}
    except BaseException as exc:
        result = {
            "success": False,
            "output": "",
            "error": f"{type(exc).__name__}: {str(exc)[:500]}",
        }
    sys.stdout.write(json.dumps(result, ensure_ascii=False))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
