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
$BaseArgs = @($InstallScript, "--model", "qwen4", "--profile", "scientific_full")

& $PythonExe.Source @PyArgs @BaseArgs @args
exit $LASTEXITCODE
