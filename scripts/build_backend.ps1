<#
.SYNOPSIS
    Build the Quantiva Desktop Backend with PyInstaller (--onedir, CPU-only).

.DESCRIPTION
    1. Creates / reuses a build-only virtual environment under backend/.venv-build
    2. Installs CPU-only PyTorch (saves > 2 GB vs full CUDA bundle)
    3. Installs project dependencies + PyInstaller
    4. Runs PyInstaller with backend/quantiva-backend.spec
    5. Smoke-tests the built executable on an ephemeral port
    6. Reports pass / fail

.PARAMETER SkipVenv
    Reuse an existing .venv-build without reinstalling packages.

.PARAMETER UseVenv
    Path to an existing Python virtual environment to use for the PyInstaller
    build instead of creating backend/.venv-build.

.PARAMETER SkipSmokeTest
    Skip the post-build startup/health/shutdown verification.

.PARAMETER Console
    Build with console=True (shows terminal window; useful for debugging).

.PARAMETER TestPort
    Port for the smoke test health check (default: 0 = auto-assigned).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\build_backend.ps1
    powershell -ExecutionPolicy Bypass -File scripts\build_backend.ps1 -Console -SkipSmokeTest
#>
[CmdletBinding()]
param(
    [switch]$SkipVenv,
    [string]$UseVenv = "",
    [switch]$SkipSmokeTest,
    [switch]$Console,
    [int]$TestPort = 0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# -- Paths ---------------------------------------------------------------------

$RepoRoot = (Resolve-Path "$PSScriptRoot\..").Path
$BackendDir = Join-Path $RepoRoot "backend"
$VenvDir = Join-Path $BackendDir ".venv-build"
$SpecFile = Join-Path $BackendDir "quantiva-backend.spec"
$DistDir = Join-Path (Join-Path $BackendDir "dist") "quantiva-backend"
$ExePath = Join-Path $DistDir "quantiva-backend.exe"

Write-Host ""
Write-Host "+==================================================================+" -ForegroundColor Cyan
Write-Host "|          Quantiva Desktop Backend - PyInstaller Build            |" -ForegroundColor Cyan
Write-Host "+==================================================================+" -ForegroundColor Cyan
Write-Host ""

# -- 1. Validate prerequisites -------------------------------------------------

Write-Host "[1/5] Checking prerequisites..." -ForegroundColor Yellow

$PythonCmd = $null
$PythonExe = $null
if ($UseVenv) {
    Write-Host "       Python: using specified -UseVenv ($UseVenv)"
}
else {
    $PythonCmd = @(Get-Command python -ErrorAction SilentlyContinue)[0]
    $PythonExe = if ($PythonCmd) { $PythonCmd.Source } else { $null }
    if (-not $PythonExe) {
        Write-Error "Python is not on PATH. Install Python 3.11+ and try again."
        exit 1
    }

    $PrevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $PyVersion = & $PythonExe --version 2>&1
    }
    finally {
        $ErrorActionPreference = $PrevEAP
    }
    Write-Host "       Python: $PyVersion ($PythonExe)"
}

if (-not (Test-Path $SpecFile)) {
    Write-Error "Spec file not found: $SpecFile"
    exit 1
}
Write-Host "       Spec:   $SpecFile"
Write-Host ""

# -- 2. Create / activate build venv -------------------------------------------

Write-Host "[2/5] Preparing build virtual environment..." -ForegroundColor Yellow

if ($UseVenv) {
    $ResolvedUseVenv = if ([System.IO.Path]::IsPathRooted($UseVenv)) {
        $UseVenv
    }
    else {
        (Resolve-Path (Join-Path $RepoRoot $UseVenv)).Path
    }
    $VenvDir = $ResolvedUseVenv
    $VenvScriptsDir = Join-Path $VenvDir "Scripts"
    $VenvPython = Join-Path $VenvScriptsDir "python.exe"
    $VenvPip = Join-Path $VenvScriptsDir "pip.exe"
    if (-not (Test-Path $VenvPython)) {
        Write-Error "Specified -UseVenv python not found: $VenvPython"
        exit 1
    }
    Write-Host "       Using pre-configured venv: $VenvDir"
}
else {
    $DefaultVenvScripts = Join-Path $VenvDir "Scripts"
    if ($SkipVenv -and (Test-Path (Join-Path $DefaultVenvScripts "python.exe"))) {
        Write-Host "       Reusing existing venv: $VenvDir"
    }
    else {
        if (Test-Path $VenvDir) {
            Write-Host "       Removing stale venv..."
            Remove-Item -Recurse -Force $VenvDir
        }
        Write-Host "       Creating venv..."
        & python -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { Write-Error "Failed to create venv."; exit 1 }
    }

    $VenvPython = Join-Path $DefaultVenvScripts "python.exe"
    $VenvPip = Join-Path $DefaultVenvScripts "pip.exe"

    # Upgrade pip + install build tooling
    Write-Host "       Upgrading pip..."
    $PrevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $VenvPython -m pip install --quiet --upgrade pip setuptools wheel 2>&1 | Out-Null

        # -- 3. Install CPU-only PyTorch + project deps ------------------------

        Write-Host "[3/5] Installing dependencies (CPU-only PyTorch)..." -ForegroundColor Yellow

        # Install CPU-only PyTorch pinned to requirements.txt version from the official CPU index.
        # This saves > 2 GB compared to the full CUDA-bundled wheel and prevents requirements.txt
        # from replacing CPU torch with a CUDA wheel.
        Write-Host "       Installing CPU-only PyTorch (torch==2.15.0)..."
        & $VenvPip install --quiet `
            "torch==2.15.0" `
            --index-url https://download.pytorch.org/whl/cpu 2>&1 |
        ForEach-Object { "$_" } |
        Select-String -Pattern "ERROR|error" -SimpleMatch | ForEach-Object { Write-Warning $_ }
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Failed to install CPU-only PyTorch (exit code $LASTEXITCODE)."
            exit 1
        }

        # Install project requirements.
        $RequirementsFile = Join-Path $BackendDir "requirements.txt"
        if (Test-Path $RequirementsFile) {
            Write-Host "       Installing requirements.txt..."
            & $VenvPip install --quiet -r $RequirementsFile 2>&1 |
            ForEach-Object { "$_" } |
            Select-String -Pattern "ERROR|error" -SimpleMatch | ForEach-Object { Write-Warning $_ }
            if ($LASTEXITCODE -ne 0) {
                Write-Error "Failed to install backend/requirements.txt (exit code $LASTEXITCODE)."
                exit 1
            }
        }
        else {
            Write-Warning "       No requirements.txt found - skipping."
        }
    }
    finally {
        $ErrorActionPreference = $PrevEAP
    }
}

# Install pinned PyInstaller version if missing or mismatched.
$PyInstallerVersion = "6.22.3"
$PrevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    $CurrentPyInstallerVersion = (& $VenvPython -c "import importlib.metadata as m`ntry:`n print(m.version('pyinstaller'))`nexcept m.PackageNotFoundError:`n pass" 2>$null | Out-String).Trim()
}
finally {
    $ErrorActionPreference = $PrevEAP
}
if ($CurrentPyInstallerVersion -ne $PyInstallerVersion) {
    Write-Host "       Installing PyInstaller ($PyInstallerVersion)..."
    $PrevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $VenvPip install --quiet "pyinstaller==$PyInstallerVersion" 2>&1 | Out-Null
        $PipExit = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $PrevEAP
    }
    if ($PipExit -ne 0) { Write-Error "Failed to install pyinstaller==$PyInstallerVersion."; exit 1 }
}
else {
    Write-Host "       PyInstaller $PyInstallerVersion ready."
}

# Report portable Tesseract bundling input status (PKG-05).
$TesseractVendorDir = Join-Path (Join-Path $BackendDir "vendor") "tesseract"
$TesseractAppVendorDir = Join-Path (Join-Path (Join-Path $BackendDir "app") "ingestion") "vendor\tesseract"
$BundledTesseractExe = $null
foreach ($candidateDir in @($TesseractVendorDir, $TesseractAppVendorDir)) {
    $exeCandidate = Join-Path $candidateDir "tesseract.exe"
    if (Test-Path $exeCandidate) {
        $BundledTesseractExe = $exeCandidate
        break
    }
}
if ($BundledTesseractExe) {
    Write-Host "       Portable Tesseract found: $BundledTesseractExe (will be bundled into _internal/tesseract)" -ForegroundColor Green
}
else {
    Write-Host "       Portable Tesseract not present at backend/vendor/tesseract/tesseract.exe - runtime OCR will report ocr_available=false unless installed separately." -ForegroundColor DarkYellow
}

Write-Host "       All dependencies installed."
Write-Host ""

# -- 4. Run PyInstaller --------------------------------------------------------

Write-Host "[4/5] Running PyInstaller..." -ForegroundColor Yellow

# Clean previous build artifacts for reproducibility.
$BuildDir = Join-Path $BackendDir "build"
if (Test-Path (Join-Path $BuildDir "quantiva-backend")) {
    Remove-Item -Recurse -Force (Join-Path $BuildDir "quantiva-backend")
}
if (Test-Path $DistDir) {
    Remove-Item -Recurse -Force $DistDir
}

# Set environment for the spec file.
$env:QUANTIVA_BUILD_CONSOLE = if ($Console) { "1" } else { "" }

# Run PyInstaller from the backend directory so relative paths in the spec resolve.
Push-Location $BackendDir
try {
    $PyInstallerExe = Join-Path (Join-Path $VenvDir "Scripts") "pyinstaller.exe"
    $PrevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $PyInstallerExe --noconfirm --clean $SpecFile 2>&1 | ForEach-Object {
            $line = "$_"
            if ($line -match "ERROR|CRITICAL|error:") {
                Write-Host "  $line" -ForegroundColor Red
            }
            elseif ($line -match "WARNING|warn") {
                Write-Host "  $line" -ForegroundColor DarkYellow
            }
            else {
                Write-Host "  $line" -ForegroundColor DarkGray
            }
        }
        $PyInstallerExit = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $PrevEAP
    }
    if ($PyInstallerExit -ne 0) {
        Write-Error "PyInstaller failed with exit code $PyInstallerExit."
        exit 1
    }
}
finally {
    Pop-Location
}

# Verify output exists.
if (-not (Test-Path $ExePath)) {
    Write-Error "Build succeeded but executable not found at: $ExePath"
    exit 1
}

$ExeSize = (Get-Item $ExePath).Length / 1MB
$DirSize = (Get-ChildItem $DistDir -Recurse -File | Measure-Object -Property Length -Sum).Sum / 1MB
Write-Host ""
Write-Host "       Build complete!" -ForegroundColor Green
Write-Host "       Executable:  $ExePath"
Write-Host "       EXE size:    $([math]::Round($ExeSize, 1)) MB"
Write-Host "       Bundle size: $([math]::Round($DirSize, 1)) MB"
Write-Host ""

# -- 5. Smoke test -------------------------------------------------------------

if ($SkipSmokeTest) {
    Write-Host "[5/5] Smoke test skipped (-SkipSmokeTest)." -ForegroundColor DarkYellow
    Write-Host ""
    Write-Host "BUILD PASSED" -ForegroundColor Green
    exit 0
}

Write-Host "[5/5] Running smoke test..." -ForegroundColor Yellow

# Pick an ephemeral port if TestPort is 0.
if ($TestPort -eq 0) {
    $Listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
    $Listener.Start()
    $TestPort = $Listener.LocalEndpoint.Port
    $Listener.Stop()
}

$SmokeToken = "smoke-test-token-$(Get-Random)"
$HealthUrl = "http://127.0.0.1:$TestPort/api/v1/system/health"
$SmokeBuildDir = Join-Path $BackendDir "build"
$SmokeStdOutLog = Join-Path $SmokeBuildDir "smoke-stdout.log"
$SmokeStdErrLog = Join-Path $SmokeBuildDir "smoke-stderr.log"
$SmokeDataDir = Join-Path $SmokeBuildDir "smoke-data"
if (Test-Path $SmokeDataDir) {
    Remove-Item -Recurse -Force $SmokeDataDir
}
New-Item -ItemType Directory -Force -Path $SmokeDataDir | Out-Null
$PrevQuantivaDataDir = $env:QUANTIVA_DATA_DIR
$env:QUANTIVA_DATA_DIR = $SmokeDataDir

Write-Host "       Port:  $TestPort"
Write-Host "       URL:   $HealthUrl"

# Start the backend process (capture OS Handle immediately so ExitCode stays readable after exit).
try {
    $BackendProcess = Start-Process -FilePath $ExePath `
        -ArgumentList "--port", $TestPort, "--token", $SmokeToken `
        -PassThru `
        -NoNewWindow `
        -RedirectStandardOutput $SmokeStdOutLog `
        -RedirectStandardError  $SmokeStdErrLog
    $null = $BackendProcess.Handle
}
finally {
    $env:QUANTIVA_DATA_DIR = $PrevQuantivaDataDir
}

Write-Host "       PID:   $($BackendProcess.Id)"
Write-Host "       Waiting for health endpoint..."

# Poll the health endpoint.
$MaxWait = 90        # seconds (transformers model load can take a while)
$PollMs = 2000      # milliseconds between polls
$Elapsed = 0
$Healthy = $false

while ($Elapsed -lt $MaxWait) {
    Start-Sleep -Milliseconds $PollMs
    $Elapsed += ($PollMs / 1000)

    # Check if process died.
    if ($BackendProcess.HasExited) {
        $ExitCode = $BackendProcess.ExitCode
        Write-Host ""
        Write-Error "Backend process exited prematurely with code $ExitCode."
        $StdErr = Get-Content $SmokeStdErrLog -ErrorAction SilentlyContinue
        if ($StdErr) {
            Write-Host "--- stderr ---" -ForegroundColor Red
            $StdErr | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
        }
        exit 1
    }

    try {
        $Response = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 5 -ErrorAction Stop
        if ($Response.StatusCode -eq 200) {
            $Healthy = $true
            break
        }
    }
    catch {
        # Connection refused or timeout - keep polling.
        Write-Host "       ... waiting ($Elapsed/$MaxWait s)" -ForegroundColor DarkGray
    }
}

# Graceful shutdown via authenticated desktop IPC endpoint (PKG-06).
$GracefulExit = $false
$ShutdownError = $null
if ($Healthy) {
    $ShutdownUrl = "http://127.0.0.1:$TestPort/api/v1/system/shutdown"
    Write-Host "       Requesting graceful shutdown via POST $ShutdownUrl (PID $($BackendProcess.Id))..."
    try {
        $ShutdownResp = Invoke-WebRequest `
            -Uri $ShutdownUrl `
            -Method Post `
            -Headers @{ "X-Quantiva-Token" = $SmokeToken } `
            -UseBasicParsing `
            -TimeoutSec 5 `
            -ErrorAction Stop
        if ($ShutdownResp.StatusCode -ne 200) {
            $ShutdownError = "Unexpected shutdown HTTP status: $($ShutdownResp.StatusCode)"
        }
        elseif ($BackendProcess.WaitForExit(10000)) {
            $BackendProcess.WaitForExit()
            $ExitCode = $BackendProcess.ExitCode
            if ($ExitCode -eq 0) {
                $GracefulExit = $true
            }
            else {
                $ShutdownError = "Backend exited with non-zero code $ExitCode after shutdown request."
            }
        }
        else {
            $ShutdownError = "Backend did not exit within 10 seconds after POST /api/v1/system/shutdown."
        }
    }
    catch {
        $ShutdownError = "Graceful shutdown request failed: $($_.Exception.Message)"
    }
}

if (-not $GracefulExit -and -not $BackendProcess.HasExited) {
    Write-Host "       Graceful shutdown did not complete cleanly; forcing termination of PID $($BackendProcess.Id)..." -ForegroundColor Red
    try {
        Stop-Process -Id $BackendProcess.Id -Force -ErrorAction SilentlyContinue
        $null = $BackendProcess.WaitForExit(5000)
    }
    catch {
        # Best-effort cleanup.
    }
}

if ($Healthy -and $GracefulExit) {
    Write-Host ""
    Write-Host "+==================================================================+" -ForegroundColor Green
    Write-Host "|   SMOKE TEST PASSED - health=200 & clean shutdown exit code 0    |" -ForegroundColor Green
    Write-Host "+==================================================================+" -ForegroundColor Green
    Write-Host ""
    Write-Host "       Startup time: ~$Elapsed s"
    Write-Host "       Exit code:    $($BackendProcess.ExitCode)"
    Write-Host "       Executable:   $ExePath"
    Write-Host ""
    Write-Host "BUILD PASSED" -ForegroundColor Green
    exit 0
}
else {
    Write-Host ""
    Write-Host "+==================================================================+" -ForegroundColor Red
    if (-not $Healthy) {
        Write-Host "|   SMOKE TEST FAILED - no 200 within $MaxWait seconds               |" -ForegroundColor Red
    }
    else {
        Write-Host "|   SMOKE TEST FAILED - graceful shutdown verification failed      |" -ForegroundColor Red
    }
    Write-Host "+==================================================================+" -ForegroundColor Red
    Write-Host ""
    if ($ShutdownError) {
        Write-Host "       Shutdown error: $ShutdownError" -ForegroundColor Red
    }
    $StdOut = Get-Content $SmokeStdOutLog -ErrorAction SilentlyContinue -Tail 30
    $StdErr = Get-Content $SmokeStdErrLog -ErrorAction SilentlyContinue -Tail 30
    if ($StdOut) {
        Write-Host "--- stdout (last 30 lines) ---" -ForegroundColor Yellow
        $StdOut | ForEach-Object { Write-Host "  $_" }
    }
    if ($StdErr) {
        Write-Host "--- stderr (last 30 lines) ---" -ForegroundColor Red
        $StdErr | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
    }
    Write-Host ""
    Write-Host "BUILD FAILED" -ForegroundColor Red
    exit 1
}
