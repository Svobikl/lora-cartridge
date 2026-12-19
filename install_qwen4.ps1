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

# Usage: .\install_qwen4.ps1 [--quant UNBOUND-RCO-IQ3_XXS|GSQ-RCO-IQ3_XXS|GSQ-RCO-IQ3_S|GSQ-RCO-IQ2_S|UD-IQ3_S|UD-IQ4_XS|UD-Q4_K_M|UD-Q4_K_XL|UD-Q6_K_XL|Q8_0|BF16] [--lang_pack none|cz|full] [--non-interactive] [--dry-run]
$InstallScript = Join-Path $RepoRoot "install.py"
$BaseArgs = @($InstallScript, "--model", "qwen4", "--profile", "scientific_full")

& $PythonExe.Source @PyArgs @BaseArgs @args
exit $LASTEXITCODE
