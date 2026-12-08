[CmdletBinding()]
param(
    [string]$InstallDir = ".",
    [string]$Profile = "basic",
    [string]$Model = "both",
    [string]$Quant = "",
    [string]$QwenQuant = "",
    [string]$InklingQuant = "",
    [string]$Qwen4Quant = "",
    [string]$Engine = "",
    [switch]$NonInteractive,
    [switch]$IncludeHomelab,
    [switch]$DryRun,
    [switch]$BuildLlamaCpp,
    [switch]$BuildStrata,
    [switch]$BuildEngine,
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
$ForwardArgs = @($InstallScript, "--install-dir", $InstallDir, "--profile", $Profile, "--model", $Model)
if ($Quant) { $ForwardArgs += @("--quant", $Quant) }
if ($QwenQuant) { $ForwardArgs += @("--qwen-quant", $QwenQuant) }
if ($InklingQuant) { $ForwardArgs += @("--inkling-quant", $InklingQuant) }
if ($Qwen4Quant) { $ForwardArgs += @("--qwen4-quant", $Qwen4Quant) }
if ($Engine) { $ForwardArgs += @("--engine", $Engine) }
if ($NonInteractive) { $ForwardArgs += "--non-interactive" }
if ($IncludeHomelab) { $ForwardArgs += "--include-homelab" }
if ($DryRun) { $ForwardArgs += "--dry-run" }
if ($BuildLlamaCpp) { $ForwardArgs += "--build-llama-cpp" }
if ($BuildStrata) { $ForwardArgs += "--build-strata" }
if ($BuildEngine) { $ForwardArgs += "--build-engine" }
if ($WithMlx) { $ForwardArgs += "--with-mlx" }
if ($DetectOnly) { $ForwardArgs += "--detect-only" }

& $PythonExe.Source @PyArgs @ForwardArgs
exit $LASTEXITCODE
