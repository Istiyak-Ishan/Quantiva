#!/usr/bin/env bash
# ==============================================================================
# scripts/build_backend.sh
# Build the Quantiva Desktop Backend with PyInstaller (--onedir, CPU-only)
# on Linux and macOS (POSIX bash mirror of scripts/build_backend.ps1).
#
# Usage:
#   ./scripts/build_backend.sh
#   ./scripts/build_backend.sh --use-venv .venv --skip-smoke-test
#   ./scripts/build_backend.sh --skip-venv --console --test-port 18080
# ==============================================================================

set -euo pipefail

# -- CLI arguments -------------------------------------------------------------

SKIP_VENV=0
USE_VENV=""
SKIP_SMOKE_TEST=0
CONSOLE=0
TEST_PORT=0

usage() {
    cat <<'EOF'
Usage: scripts/build_backend.sh [OPTIONS]

Options:
  --skip-venv           Reuse an existing backend/.venv-build without recreating it.
  --use-venv PATH       Use an existing Python virtual environment instead of backend/.venv-build.
  --skip-smoke-test     Skip the post-build startup/health/shutdown verification.
  --console             Build with QUANTIVA_BUILD_CONSOLE=1.
  --test-port PORT      Port for the smoke test health check (default: 0 = auto-assigned).
  -h, --help            Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-venv)
            SKIP_VENV=1
            shift
            ;;
        --use-venv)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: --use-venv requires a path argument." >&2
                exit 1
            fi
            USE_VENV="$2"
            shift 2
            ;;
        --use-venv=*)
            USE_VENV="${1#*=}"
            shift
            ;;
        --skip-smoke-test)
            SKIP_SMOKE_TEST=1
            shift
            ;;
        --console)
            CONSOLE=1
            shift
            ;;
        --test-port)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: --test-port requires a port number." >&2
                exit 1
            fi
            TEST_PORT="$2"
            shift 2
            ;;
        --test-port=*)
            TEST_PORT="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

# -- Paths ---------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BACKEND_DIR="${REPO_ROOT}/backend"
VENV_DIR="${BACKEND_DIR}/.venv-build"
SPEC_FILE="${BACKEND_DIR}/quantiva-backend.spec"
DIST_DIR="${BACKEND_DIR}/dist/quantiva-backend"
BIN_PATH="${DIST_DIR}/quantiva-backend"
OS_NAME="$(uname -s)"

echo ""
echo "+==================================================================+"
echo "|          Quantiva Desktop Backend - PyInstaller Build            |"
echo "+==================================================================+"
echo ""

# -- 1. Validate prerequisites -------------------------------------------------

echo "[1/5] Checking prerequisites..."

PYTHON_EXE=""
if [[ -n "${USE_VENV}" ]]; then
    echo "       Python: using specified --use-venv (${USE_VENV})"
else
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_EXE="$(command -v python3)"
    elif command -v python >/dev/null 2>&1; then
        PYTHON_EXE="$(command -v python)"
    else
        echo "ERROR: python3 is not on PATH. Install Python 3.11+ and try again." >&2
        exit 1
    fi
    PY_VERSION="$("${PYTHON_EXE}" --version 2>&1)"
    echo "       Python: ${PY_VERSION} (${PYTHON_EXE})"
fi

if [[ ! -f "${SPEC_FILE}" ]]; then
    echo "ERROR: Spec file not found: ${SPEC_FILE}" >&2
    exit 1
fi
echo "       Spec:   ${SPEC_FILE}"
echo ""

# -- 2. Create / activate build venv -------------------------------------------

echo "[2/5] Preparing build virtual environment..."

if [[ -n "${USE_VENV}" ]]; then
    if [[ "${USE_VENV}" = /* ]]; then
        RESOLVED_USE_VENV="${USE_VENV}"
    else
        RESOLVED_USE_VENV="$(cd "${REPO_ROOT}/${USE_VENV}" && pwd)"
    fi
    VENV_DIR="${RESOLVED_USE_VENV}"
    VENV_PYTHON="${VENV_DIR}/bin/python"
    VENV_PIP="${VENV_DIR}/bin/pip"
    if [[ ! -x "${VENV_PYTHON}" ]]; then
        echo "ERROR: Specified --use-venv python not found or not executable: ${VENV_PYTHON}" >&2
        exit 1
    fi
    echo "       Using pre-configured venv: ${VENV_DIR}"
else
    if [[ "${SKIP_VENV}" -eq 1 && -x "${VENV_DIR}/bin/python" ]]; then
        echo "       Reusing existing venv: ${VENV_DIR}"
    else
        if [[ -d "${VENV_DIR}" ]]; then
            echo "       Removing stale venv..."
            rm -rf "${VENV_DIR}"
        fi
        echo "       Creating venv..."
        "${PYTHON_EXE}" -m venv "${VENV_DIR}"
    fi

    VENV_PYTHON="${VENV_DIR}/bin/python"
    VENV_PIP="${VENV_DIR}/bin/pip"

    echo "       Upgrading pip..."
    "${VENV_PYTHON}" -m pip install --quiet --upgrade pip setuptools wheel

    # -- 3. Install CPU-only PyTorch + project deps ----------------------------

    echo "[3/5] Installing dependencies (CPU-only PyTorch)..."

    if [[ "${OS_NAME}" == "Darwin" ]]; then
        echo "       Installing PyTorch (macOS default wheel)..."
        "${VENV_PIP}" install --quiet torch torchvision torchaudio
    else
        echo "       Installing CPU-only PyTorch..."
        "${VENV_PIP}" install --quiet \
            torch torchvision torchaudio \
            --index-url https://download.pytorch.org/whl/cpu
    fi

    REQUIREMENTS_FILE="${BACKEND_DIR}/requirements.txt"
    if [[ -f "${REQUIREMENTS_FILE}" ]]; then
        echo "       Installing requirements.txt..."
        "${VENV_PIP}" install --quiet -r "${REQUIREMENTS_FILE}"
    else
        echo "WARNING: No requirements.txt found - skipping." >&2
    fi
fi

# Install pinned PyInstaller version if missing or mismatched.
PYINSTALLER_VERSION="6.22.3"
CURRENT_PYINSTALLER_VERSION="$("${VENV_PYTHON}" -c "import PyInstaller; print(PyInstaller.__version__)" 2>/dev/null || true)"
if [[ "${CURRENT_PYINSTALLER_VERSION}" != "${PYINSTALLER_VERSION}" ]]; then
    echo "       Installing PyInstaller (${PYINSTALLER_VERSION})..."
    "${VENV_PIP}" install --quiet "pyinstaller==${PYINSTALLER_VERSION}"
else
    echo "       PyInstaller ${PYINSTALLER_VERSION} ready."
fi

# Report portable Tesseract bundling input status.
BUNDLED_TESSERACT=""
for candidate_dir in \
    "${BACKEND_DIR}/vendor/tesseract" \
    "${BACKEND_DIR}/app/ingestion/vendor/tesseract"; do
    if [[ -f "${candidate_dir}/tesseract" ]]; then
        BUNDLED_TESSERACT="${candidate_dir}/tesseract"
        break
    fi
done
if [[ -n "${BUNDLED_TESSERACT}" ]]; then
    echo "       Portable Tesseract found: ${BUNDLED_TESSERACT} (will be bundled into _internal/tesseract)"
else
    echo "       Portable Tesseract not present at backend/vendor/tesseract/tesseract - runtime OCR will report ocr_available=false unless installed separately."
fi

echo "       All dependencies installed."
echo ""

# -- 4. Run PyInstaller --------------------------------------------------------

echo "[4/5] Running PyInstaller..."

BUILD_DIR="${BACKEND_DIR}/build"
rm -rf "${BUILD_DIR}/quantiva-backend" "${DIST_DIR}"

if [[ "${CONSOLE}" -eq 1 ]]; then
    export QUANTIVA_BUILD_CONSOLE="1"
else
    export QUANTIVA_BUILD_CONSOLE=""
fi

PYINSTALLER_BIN="${VENV_DIR}/bin/pyinstaller"
if [[ ! -x "${PYINSTALLER_BIN}" ]]; then
    echo "ERROR: PyInstaller executable not found at: ${PYINSTALLER_BIN}" >&2
    exit 1
fi

(
    cd "${BACKEND_DIR}"
    "${PYINSTALLER_BIN}" --noconfirm --clean "${SPEC_FILE}"
)

if [[ ! -f "${BIN_PATH}" ]]; then
    echo "ERROR: Build succeeded but executable not found at: ${BIN_PATH}" >&2
    exit 1
fi

chmod +x "${BIN_PATH}"

BIN_SIZE_MB="$("${VENV_PYTHON}" -c "import os; print(f'{os.path.getsize(r\"${BIN_PATH}\") / (1024*1024):.1f}')")"
DIR_SIZE_MB="$("${VENV_PYTHON}" -c "import os; total = sum(os.path.getsize(os.path.join(r, f)) for r, _, files in os.walk(r\"${DIST_DIR}\") for f in files); print(f'{total / (1024*1024):.1f}')")"

echo ""
echo "       Build complete!"
echo "       Executable:  ${BIN_PATH}"
echo "       Binary size: ${BIN_SIZE_MB} MB"
echo "       Bundle size: ${DIR_SIZE_MB} MB"
echo ""

# -- 5. Smoke test -------------------------------------------------------------

if [[ "${SKIP_SMOKE_TEST}" -eq 1 ]]; then
    echo "[5/5] Smoke test skipped (--skip-smoke-test)."
    echo ""
    echo "BUILD PASSED"
    exit 0
fi

echo "[5/5] Running smoke test..."

if [[ "${TEST_PORT}" -eq 0 ]]; then
    TEST_PORT="$("${VENV_PYTHON}" -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1]); s.close()")"
fi

SMOKE_TOKEN="smoke-test-token-${RANDOM}-$$"
HEALTH_URL="http://127.0.0.1:${TEST_PORT}/api/v1/system/health"
SHUTDOWN_URL="http://127.0.0.1:${TEST_PORT}/api/v1/system/shutdown"
SMOKE_STDOUT_LOG="${BUILD_DIR}/smoke-stdout.log"
SMOKE_STDERR_LOG="${BUILD_DIR}/smoke-stderr.log"
SMOKE_DATA_DIR="${BUILD_DIR}/smoke-data"

rm -rf "${SMOKE_DATA_DIR}"
mkdir -p "${SMOKE_DATA_DIR}"

echo "       Port:  ${TEST_PORT}"
echo "       URL:   ${HEALTH_URL}"

BACKEND_PID=""
cleanup_backend() {
    if [[ -n "${BACKEND_PID}" ]] && kill -0 "${BACKEND_PID}" 2>/dev/null; then
        kill -TERM "${BACKEND_PID}" 2>/dev/null || true
        sleep 1
        kill -KILL "${BACKEND_PID}" 2>/dev/null || true
        wait "${BACKEND_PID}" 2>/dev/null || true
    fi
}
trap cleanup_backend EXIT

QUANTIVA_DATA_DIR="${SMOKE_DATA_DIR}" \
    "${BIN_PATH}" --port "${TEST_PORT}" --token "${SMOKE_TOKEN}" \
    >"${SMOKE_STDOUT_LOG}" 2>"${SMOKE_STDERR_LOG}" &
BACKEND_PID=$!

echo "       PID:   ${BACKEND_PID}"
echo "       Waiting for health endpoint..."

http_get_status() {
    local url="$1"
    "${VENV_PYTHON}" - "$url" <<'PY'
import sys, urllib.request, urllib.error
try:
    with urllib.request.urlopen(sys.argv[1], timeout=5) as resp:
        print(resp.status)
except urllib.error.HTTPError as exc:
    print(exc.code)
except Exception:
    print(0)
PY
}

http_post_shutdown_status() {
    local url="$1"
    local token="$2"
    "${VENV_PYTHON}" - "$url" "$token" <<'PY'
import sys, urllib.request, urllib.error
req = urllib.request.Request(
    sys.argv[1],
    data=b"",
    method="POST",
    headers={"X-Quantiva-Token": sys.argv[2]},
)
try:
    with urllib.request.urlopen(req, timeout=5) as resp:
        print(resp.status)
except urllib.error.HTTPError as exc:
    print(exc.code)
except Exception:
    print(0)
PY
}

MAX_WAIT=90
POLL_SEC=2
ELAPSED=0
HEALTHY=0

while [[ "${ELAPSED}" -lt "${MAX_WAIT}" ]]; do
    sleep "${POLL_SEC}"
    ELAPSED=$((ELAPSED + POLL_SEC))

    if ! kill -0 "${BACKEND_PID}" 2>/dev/null; then
        set +e
        wait "${BACKEND_PID}"
        EXIT_CODE=$?
        set -e
        BACKEND_PID=""
        echo ""
        echo "ERROR: Backend process exited prematurely with code ${EXIT_CODE}." >&2
        if [[ -s "${SMOKE_STDERR_LOG}" ]]; then
            echo "--- stderr ---" >&2
            cat "${SMOKE_STDERR_LOG}" >&2
        fi
        exit 1
    fi

    STATUS_CODE="$(http_get_status "${HEALTH_URL}")"
    if [[ "${STATUS_CODE}" == "200" ]]; then
        HEALTHY=1
        break
    fi
    echo "       ... waiting (${ELAPSED}/${MAX_WAIT} s)"
done

GRACEFUL_EXIT=0
SHUTDOWN_ERROR=""
FINAL_EXIT_CODE=""

if [[ "${HEALTHY}" -eq 1 ]]; then
    echo "       Requesting graceful shutdown via POST ${SHUTDOWN_URL} (PID ${BACKEND_PID})..."
    SHUTDOWN_STATUS="$(http_post_shutdown_status "${SHUTDOWN_URL}" "${SMOKE_TOKEN}")"
    if [[ "${SHUTDOWN_STATUS}" != "200" ]]; then
        SHUTDOWN_ERROR="Unexpected shutdown HTTP status: ${SHUTDOWN_STATUS}"
    else
        WAIT_ELAPSED=0
        while [[ "${WAIT_ELAPSED}" -lt 10 ]]; do
            if ! kill -0 "${BACKEND_PID}" 2>/dev/null; then
                set +e
                wait "${BACKEND_PID}"
                FINAL_EXIT_CODE=$?
                set -e
                BACKEND_PID=""
                if [[ "${FINAL_EXIT_CODE}" -eq 0 ]]; then
                    GRACEFUL_EXIT=1
                else
                    SHUTDOWN_ERROR="Backend exited with non-zero code ${FINAL_EXIT_CODE} after shutdown request."
                fi
                break
            fi
            sleep 1
            WAIT_ELAPSED=$((WAIT_ELAPSED + 1))
        done
        if [[ "${GRACEFUL_EXIT}" -eq 0 && -z "${SHUTDOWN_ERROR}" ]]; then
            SHUTDOWN_ERROR="Backend did not exit within 10 seconds after POST /api/v1/system/shutdown."
        fi
    fi
fi

if [[ "${HEALTHY}" -eq 1 && "${GRACEFUL_EXIT}" -eq 1 ]]; then
    echo ""
    echo "+==================================================================+"
    echo "|   SMOKE TEST PASSED - health=200 & clean shutdown exit code 0    |"
    echo "+==================================================================+"
    echo ""
    echo "       Startup time: ~${ELAPSED} s"
    echo "       Exit code:    ${FINAL_EXIT_CODE}"
    echo "       Executable:   ${BIN_PATH}"
    echo ""
    echo "BUILD PASSED"
    exit 0
else
    echo ""
    echo "+==================================================================+"
    if [[ "${HEALTHY}" -eq 0 ]]; then
        echo "|   SMOKE TEST FAILED - no 200 within ${MAX_WAIT} seconds               |"
    else
        echo "|   SMOKE TEST FAILED - graceful shutdown verification failed      |"
    fi
    echo "+==================================================================+"
    echo ""
    if [[ -n "${SHUTDOWN_ERROR}" ]]; then
        echo "       Shutdown error: ${SHUTDOWN_ERROR}" >&2
    fi
    if [[ -s "${SMOKE_STDOUT_LOG}" ]]; then
        echo "--- stdout (last 30 lines) ---"
        tail -n 30 "${SMOKE_STDOUT_LOG}"
    fi
    if [[ -s "${SMOKE_STDERR_LOG}" ]]; then
        echo "--- stderr (last 30 lines) ---" >&2
        tail -n 30 "${SMOKE_STDERR_LOG}" >&2
    fi
    echo ""
    echo "BUILD FAILED" >&2
    exit 1
fi
