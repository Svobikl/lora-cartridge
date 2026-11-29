[CmdletBinding()]
param(
    [string]$InstallDir = ".",
    [switch]$IncludeHomelab,
    [switch]$DryRun,
    [switch]$BuildLlamaCpp,
    [switch]$WithMlx,
    [switch]$DetectOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$SrcPath = Join-Path $RepoRoot "src"

if ($env:PYTHONPATH) {
    $env:PYTHONPATH = "$SrcPath;$env:PYTHONPATH"
} else {
    $env:PYTHONPATH = $SrcPath
}

$PythonExe = Get-Command python -ErrorAction SilentlyContinue
if (-not $PythonExe) {
    $PythonExe = Get-Command py -ErrorAction SilentlyContinue
    if (-not $PythonExe) {
        Write-Error "Python 3.11+ is required on PATH."
        exit 1
    }
    $PyArgs = @("-3")
} else {
    $PyArgs = @()
}

$InstallScript = Join-Path $RepoRoot "install.py"
$ForwardArgs = @($InstallScript, "--install-dir", $InstallDir)
if ($IncludeHomelab) { $ForwardArgs += "--include-homelab" }
if ($DryRun) { $ForwardArgs += "--dry-run" }
if ($BuildLlamaCpp) { $ForwardArgs += "--build-llama-cpp" }
if ($WithMlx) { $ForwardArgs += "--with-mlx" }
if ($DetectOnly) { $ForwardArgs += "--detect-only" }

& $PythonExe.Source @PyArgs @ForwardArgs
exit $LASTEXITCODE
