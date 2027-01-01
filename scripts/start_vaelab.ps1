<#
.SYNOPSIS
    One-command local Windows launcher for VAE LAB - Synthetic Data Intelligence Platform.

.DESCRIPTION
    Starts the Streamlit application strictly bound to 127.0.0.1:8501 using the isolated
    Python 3.11.9 virtual environment at C:\venvs\vae-aug.

    By default, the launcher runs in safe read-only mode (VAE_LAB_ENV=production,
    ENABLE_TRAINING=false). Use -EnableTraining only when intentionally executing new
    isolated experiments under runs/<run_id>/.

.PARAMETER EnableTraining
    Opt in to development mode (VAE_LAB_ENV=development, ENABLE_TRAINING=true).
    New experiments write strictly under runs/ and never modify historical outputs/ or models/.

.PARAMETER VerifyHashes
    Run strict SHA-256 verification (scripts/cli.py health --verify-hashes --strict) before launch.

.PARAMETER VenvPath
    Path to the isolated Python 3.11.9 virtual environment (default: C:\venvs\vae-aug).

.PARAMETER Port
    Localhost TCP port to bind (default: 8501).

.PARAMETER DryRun
    Perform all validation checks and print the exact launch command without starting Streamlit.
#>

[CmdletBinding()]
param(
    [switch]$EnableTraining,
    [switch]$VerifyHashes,
    [string]$VenvPath = "C:\venvs\vae-aug",
    [ValidateRange(1, 65535)]
    [int]$Port = 8501,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ExpectedPythonVersion = "3.11.9"
$BindAddress = "127.0.0.1"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = Join-Path $VenvPath "Scripts\python.exe"
$AppEntry = Join-Path $RepoRoot "app\Home.py"
$CliScript = Join-Path $RepoRoot "scripts\cli.py"

$OrigLocation = Get-Location
$OrigEnv = [Environment]::GetEnvironmentVariable("VAE_LAB_ENV", "Process")
$OrigTraining = [Environment]::GetEnvironmentVariable("ENABLE_TRAINING", "Process")
$OrigPythonPath = [Environment]::GetEnvironmentVariable("PYTHONPATH", "Process")

function Write-LauncherError {
    param([string]$Message)
    [Console]::Error.WriteLine("ERROR: $Message")
}

try {
    # 1. Verify virtual environment Python executable exists
    if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
        Write-LauncherError "Virtual environment Python executable not found: $PythonExe. Create the isolated Python $ExpectedPythonVersion venv or pass -VenvPath."
        exit 1
    }

    # 2. Verify required repository entry points exist
    if (-not (Test-Path -LiteralPath $AppEntry -PathType Leaf)) {
        Write-LauncherError "Application entry point not found: $AppEntry"
        exit 1
    }
    if (-not (Test-Path -LiteralPath $CliScript -PathType Leaf)) {
        Write-LauncherError "CLI script not found: $CliScript"
        exit 1
    }

    # 3. Verify Python version is exactly 3.11.9
    $ActualVersion = (& $PythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')" 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) {
        Write-LauncherError "Failed to query Python version from $PythonExe (exit code $LASTEXITCODE): $ActualVersion"
        exit 3
    }
    if ($ActualVersion -ne $ExpectedPythonVersion) {
        Write-LauncherError "Python version mismatch: expected $ExpectedPythonVersion, found '$ActualVersion' at $PythonExe."
        exit 3
    }

    # 3b. Verify required runtime packages are discoverable (no automatic installation)
    $DepCheckCode = "import importlib.util, sys; req = ['yaml', 'numpy', 'pandas', 'streamlit', 'plotly', 'PIL', 'sklearn', 'scipy', 'tensorflow']; missing = [m for m in req if importlib.util.find_spec(m) is None]; print(','.join(missing)); sys.exit(1 if missing else 0)"
    $DepCheckOut = (& $PythonExe -c $DepCheckCode 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) {
        if ([string]::IsNullOrEmpty($DepCheckOut)) {
            $DepCheckOut = "unknown"
        }
        Write-LauncherError "Required packages are missing from the configured virtual environment ($DepCheckOut). Activate the environment and install the pinned dependencies from requirements-pinned.txt."
        exit 3
    }

    # 4. Check target localhost port (never auto-terminate existing processes)
    $Listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
    if ($Listeners.Count -gt 0) {
        $Owners = $Listeners | Select-Object -ExpandProperty OwningProcess -Unique
        $OwnerDetails = foreach ($OwnerPid in $Owners) {
            $Proc = Get-Process -Id $OwnerPid -ErrorAction SilentlyContinue
            if ($null -ne $Proc) { "PID $OwnerPid ($($Proc.ProcessName))" } else { "PID $OwnerPid" }
        }
        $OwnerText = $OwnerDetails -join ", "
        Write-LauncherError "Port $Port is already in use by $OwnerText. Stop the existing process manually and retry. This launcher never terminates existing processes."
        exit 2
    }

    # 5. Configure process-scoped environment variables (restored in finally)
    if ($EnableTraining) {
        $TargetEnv = "development"
        $TargetTraining = "true"
        Write-Warning "TRAINING ENABLED (VAE_LAB_ENV=development, ENABLE_TRAINING=true). New experiments may create files under runs/. Historical outputs/ and models/ remain protected."
    }
    else {
        $TargetEnv = "production"
        $TargetTraining = "false"
    }

    $env:VAE_LAB_ENV = $TargetEnv
    $env:ENABLE_TRAINING = $TargetTraining
    $SrcDir = Join-Path $RepoRoot "src"
    if ([string]::IsNullOrEmpty($OrigPythonPath)) {
        $env:PYTHONPATH = $SrcDir
    }
    else {
        $env:PYTHONPATH = "$SrcDir;$OrigPythonPath"
    }

    Set-Location -LiteralPath $RepoRoot

    # 6. Run lightweight zero-TensorFlow CLI health check
    $HealthArgs = @($CliScript, "health", "--summary")
    if ($VerifyHashes) {
        $HealthArgs += @("--verify-hashes", "--strict")
        Write-Host "Running strict health check with SHA-256 verification..." -ForegroundColor Cyan
    }
    else {
        Write-Host "Running lightweight health check..." -ForegroundColor Cyan
    }

    & $PythonExe @HealthArgs | Out-Host
    if ($LASTEXITCODE -ne 0) {
        Write-LauncherError "Health check failed (exit code $LASTEXITCODE). Aborting Streamlit launch."
        exit 4
    }

    # 7. Launch Streamlit strictly bound to 127.0.0.1:$Port
    $LocalUrl = "http://${BindAddress}:${Port}"
    $StreamlitArgs = @(
        "-m", "streamlit", "run", $AppEntry,
        "--server.address", $BindAddress,
        "--server.port", "$Port",
        "--server.headless", "true"
    )

    Write-Host ""
    Write-Host "==============================================================" -ForegroundColor DarkCyan
    Write-Host "  VAE LAB - Synthetic Data Intelligence Platform" -ForegroundColor Cyan
    Write-Host "  URL:         $LocalUrl" -ForegroundColor Green
    Write-Host "  Python:      $PythonExe ($ActualVersion)" -ForegroundColor Gray
    Write-Host "  Mode:        VAE_LAB_ENV=$TargetEnv | ENABLE_TRAINING=$TargetTraining" -ForegroundColor Gray
    Write-Host "  Hash Check:  $(if ($VerifyHashes) { 'Verified (--strict)' } else { 'Skipped (use -VerifyHashes)' })" -ForegroundColor Gray
    Write-Host "  Press Ctrl+C to stop the server." -ForegroundColor Gray
    Write-Host "==============================================================" -ForegroundColor DarkCyan
    Write-Host ""

    if ($DryRun) {
        Write-Host "DRY_RUN: $PythonExe $($StreamlitArgs -join ' ')" -ForegroundColor Yellow
        exit 0
    }

    & $PythonExe @StreamlitArgs
    exit $LASTEXITCODE
}
finally {
    Set-Location -LiteralPath $OrigLocation.Path
    if ($null -eq $OrigEnv) {
        Remove-Item Env:VAE_LAB_ENV -ErrorAction SilentlyContinue
    }
    else {
        $env:VAE_LAB_ENV = $OrigEnv
    }
    if ($null -eq $OrigTraining) {
        Remove-Item Env:ENABLE_TRAINING -ErrorAction SilentlyContinue
    }
    else {
        $env:ENABLE_TRAINING = $OrigTraining
    }
    if ($null -eq $OrigPythonPath) {
        Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    }
    else {
        $env:PYTHONPATH = $OrigPythonPath
    }
}
