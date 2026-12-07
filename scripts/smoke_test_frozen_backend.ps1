<#
.SYNOPSIS
    Release-gate smoke test for the frozen PyInstaller quantiva-backend.exe sidecar.

.DESCRIPTION
    Launches backend/dist/quantiva-backend/quantiva-backend.exe with an isolated
    temporary QUANTIVA_DATA_DIR, random ephemeral port, and random IPC token, then
    verifies:
      1. GET /api/v1/system/health returns 200 and omits local filesystem paths.
      2. OPTIONS CORS preflight with Origin: http://tauri.localhost succeeds.
      3. GET /api/v1/knowledge-bases succeeds with X-Quantiva-Token and returns
         401/403 without it.
      4. Frozen --sandbox-worker executes a Data Analyst calculation cleanly.
      5. Authenticated POST /api/v1/system/shutdown exits cleanly with code 0
         within 10 seconds.
#>
[CmdletBinding()]
param(
    [string]$ExePath = "",
    [int]$StartupTimeoutSeconds = 90
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $ExePath) {
    $ExePath = Join-Path $RepoRoot "backend\dist\quantiva-backend\quantiva-backend.exe"
}

if (-not (Test-Path -LiteralPath $ExePath -PathType Leaf)) {
    throw "Frozen backend executable not found at: $ExePath"
}

# Allocate a random unused ephemeral loopback TCP port
$TcpListener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
$TcpListener.Start()
$EphemeralPort = ($TcpListener.LocalEndpoint).Port
$TcpListener.Stop()

$RandomToken = [Guid]::NewGuid().ToString("N") + [Guid]::NewGuid().ToString("N")
$RunId = [Guid]::NewGuid().ToString("N").Substring(0, 12)
$TempRoot = Join-Path ([System.IO.Path]::GetTempPath()) "quantiva_frozen_smoke_$RunId"
$TempDataDir = Join-Path $TempRoot "data"
$ScratchDir = Join-Path $TempDataDir "sandbox_scratch"
$StdOutLog = Join-Path $TempRoot "stdout.log"
$StdErrLog = Join-Path $TempRoot "stderr.log"
$WorkerStdOut = Join-Path $TempRoot "worker_stdout.log"
$WorkerStdErr = Join-Path $TempRoot "worker_stderr.log"
$PayloadFile = Join-Path $TempRoot "sandbox_payload.json"

New-Item -ItemType Directory -Force -Path $TempDataDir, $ScratchDir | Out-Null

$BaseUrl = "http://127.0.0.1:$EphemeralPort"
$PrevDataDir = $env:QUANTIVA_DATA_DIR
$BackendProc = $null

function Assert-True {
    param(
        [bool]$Condition,
        [string]$Message
    )
    if (-not $Condition) {
        throw "Smoke check failed: $Message"
    }
}

try {
    Write-Host "[1/5] Launching frozen sidecar on $BaseUrl (isolated data: $TempDataDir)" -ForegroundColor Cyan
    $env:QUANTIVA_DATA_DIR = $TempDataDir
    $BackendProc = Start-Process -FilePath $ExePath `
        -ArgumentList "--port", "$EphemeralPort", "--token", "$RandomToken" `
        -PassThru `
        -NoNewWindow `
        -RedirectStandardOutput $StdOutLog `
        -RedirectStandardError $StdErrLog
    $null = $BackendProc.Handle

    # Wait for /api/v1/system/health to return HTTP 200
    $Deadline = (Get-Date).AddSeconds($StartupTimeoutSeconds)
    $HealthBody = $null
    while ((Get-Date) -lt $Deadline) {
        if ($BackendProc.HasExited) {
            $StdErr = Get-Content -LiteralPath $StdErrLog -ErrorAction SilentlyContinue
            throw "Frozen backend exited prematurely (code=$($BackendProc.ExitCode)). stderr: $($StdErr -join '; ')"
        }
        try {
            $HealthResp = Invoke-WebRequest -Uri "$BaseUrl/api/v1/system/health" -UseBasicParsing -TimeoutSec 5 -ErrorAction Stop
            if ($HealthResp.StatusCode -eq 200) {
                $HealthBody = $HealthResp.Content | ConvertFrom-Json
                break
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }

    Assert-True ($null -ne $HealthBody) "GET /api/v1/system/health did not return 200 within $StartupTimeoutSeconds seconds"
    $HealthProps = $HealthBody.PSObject.Properties.Name
    Assert-True ($HealthProps -notcontains "data_directory") "Health response must omit data_directory"
    Assert-True ($HealthProps -notcontains "database_path") "Health response must omit database_path"
    Write-Host "      PASS: Health returned 200 without disclosing local paths." -ForegroundColor Green

    # 2. CORS preflight with Origin: http://tauri.localhost
    Write-Host "[2/5] Verifying WebView2 CORS preflight (Origin: http://tauri.localhost)" -ForegroundColor Cyan
    $CorsResp = Invoke-WebRequest `
        -Uri "$BaseUrl/api/v1/knowledge-bases" `
        -Method Options `
        -Headers @{
            "Origin"                         = "http://tauri.localhost"
            "Access-Control-Request-Method"  = "GET"
            "Access-Control-Request-Headers" = "X-Quantiva-Token"
        } `
        -UseBasicParsing `
        -TimeoutSec 5 `
        -ErrorAction Stop
    Assert-True ($CorsResp.StatusCode -eq 200) "OPTIONS preflight returned status $($CorsResp.StatusCode)"
    $AllowOrigin = $CorsResp.Headers["Access-Control-Allow-Origin"]
    Assert-True ($AllowOrigin -eq "http://tauri.localhost") "Unexpected Access-Control-Allow-Origin: '$AllowOrigin'"
    Write-Host "      PASS: CORS preflight succeeded with Access-Control-Allow-Origin=http://tauri.localhost." -ForegroundColor Green

    # 3. IPC token enforcement on /api/v1/knowledge-bases
    Write-Host "[3/5] Verifying X-Quantiva-Token enforcement on /api/v1/knowledge-bases" -ForegroundColor Cyan
    $UnauthStatus = $null
    try {
        $null = Invoke-WebRequest -Uri "$BaseUrl/api/v1/knowledge-bases" -UseBasicParsing -TimeoutSec 5 -ErrorAction Stop
        throw "Expected HTTP 401/403 for unauthenticated GET /api/v1/knowledge-bases"
    } catch [System.Net.WebException] {
        $HttpResp = [System.Net.HttpWebResponse]$_.Exception.Response
        if ($null -ne $HttpResp) {
            $UnauthStatus = [int]$HttpResp.StatusCode
        }
    } catch {
        if ($_.Exception.PSObject.Properties["Response"] -and $_.Exception.Response) {
            $UnauthStatus = [int]$_.Exception.Response.StatusCode
        } else {
            throw
        }
    }
    Assert-True ($UnauthStatus -in 401, 403) "Unauthenticated request returned $UnauthStatus instead of 401/403"

    $AuthResp = Invoke-WebRequest `
        -Uri "$BaseUrl/api/v1/knowledge-bases" `
        -Headers @{ "X-Quantiva-Token" = $RandomToken } `
        -UseBasicParsing `
        -TimeoutSec 5 `
        -ErrorAction Stop
    Assert-True ($AuthResp.StatusCode -eq 200) "Authenticated GET /api/v1/knowledge-bases returned $($AuthResp.StatusCode)"
    Write-Host "      PASS: Unauthenticated rejected ($UnauthStatus) and authenticated succeeded (200)." -ForegroundColor Green

    # 4. Frozen --sandbox-worker Data Analyst execution check
    Write-Host "[4/5] Verifying frozen --sandbox-worker Data Analyst execution" -ForegroundColor Cyan
    $SandboxPayload = @{
        code             = "import json, pandas as pd`ndf = pd.DataFrame({'v': [10, 20, 30]})`nprint(json.dumps({'sum': int(df['v'].sum())}))"
        scratch_dir      = $ScratchDir
        max_output_bytes = 65536
        max_memory_bytes = 536870912
        timeout_seconds  = 15
    } | ConvertTo-Json -Depth 4
    [System.IO.File]::WriteAllText($PayloadFile, $SandboxPayload, [System.Text.UTF8Encoding]::new($false))

    $WorkerProc = Start-Process -FilePath $ExePath `
        -ArgumentList "--sandbox-worker", "--sandbox-payload-file", $PayloadFile `
        -PassThru `
        -NoNewWindow `
        -RedirectStandardOutput $WorkerStdOut `
        -RedirectStandardError $WorkerStdErr
    $null = $WorkerProc.Handle
    $WorkerExited = $WorkerProc.WaitForExit(30000)
    Assert-True $WorkerExited "Frozen --sandbox-worker timed out after 30s"
    $WorkerProc.WaitForExit()
    $WorkerErr = Get-Content -LiteralPath $WorkerStdErr -Raw -ErrorAction SilentlyContinue
    Assert-True ($WorkerProc.ExitCode -eq 0) "Frozen --sandbox-worker exited with code $($WorkerProc.ExitCode): $WorkerErr"
    $WorkerOutput = Get-Content -LiteralPath $WorkerStdOut -Raw -ErrorAction Stop
    $WorkerJson = $WorkerOutput | ConvertFrom-Json
    Assert-True ([bool]$WorkerJson.success) "Frozen --sandbox-worker reported failure: $($WorkerJson.error)"
    $CalcJson = $WorkerJson.output | ConvertFrom-Json
    Assert-True ($CalcJson.sum -eq 60) "Unexpected sandbox calculation output: $($WorkerJson.output)"
    Write-Host "      PASS: Frozen --sandbox-worker returned expected JSON output (sum=60)." -ForegroundColor Green

    # 5. Graceful shutdown within 10 seconds with exit code 0
    Write-Host "[5/5] Verifying graceful shutdown via POST /api/v1/system/shutdown" -ForegroundColor Cyan
    $ShutdownResp = Invoke-WebRequest `
        -Uri "$BaseUrl/api/v1/system/shutdown" `
        -Method Post `
        -Headers @{ "X-Quantiva-Token" = $RandomToken } `
        -UseBasicParsing `
        -TimeoutSec 5 `
        -ErrorAction Stop
    Assert-True ($ShutdownResp.StatusCode -eq 200) "Shutdown endpoint returned $($ShutdownResp.StatusCode)"
    $ExitedInTime = $BackendProc.WaitForExit(10000)
    Assert-True $ExitedInTime "Backend did not terminate within 10 seconds of POST /api/v1/system/shutdown"
    $BackendProc.WaitForExit()
    Assert-True ($BackendProc.ExitCode -eq 0) "Backend exited with non-zero code $($BackendProc.ExitCode)"
    Write-Host "      PASS: Frozen sidecar shut down cleanly with exit code 0." -ForegroundColor Green

    Write-Host ""
    Write-Host "FROZEN SIDECAR SMOKE TEST PASSED" -ForegroundColor Green
    exit 0
}
finally {
    $env:QUANTIVA_DATA_DIR = $PrevDataDir
    if ($null -ne $BackendProc -and -not $BackendProc.HasExited) {
        try {
            Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue
            $null = $BackendProc.WaitForExit(5000)
        } catch {
            # Ignore cleanup errors
        }
    }
    if (Test-Path -LiteralPath $TempRoot) {
        Remove-Item -LiteralPath $TempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
