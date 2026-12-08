[CmdletBinding()]
param(
    [ValidateSet("qwen4", "qwen38", "inkling")]
    [string]$Model = "qwen4",
    [int]$ServerPort = 8181,
    [int]$GatewayPort = 8090,
    [string]$TaskName = "CartridgeForgeLocalSwarm",
    [switch]$Unregister,
    [switch]$DryRun,
    [switch]$ForceStartupFallback,
    [string]$RepoRoot = "",
    [string]$StartupDir = ""
)

$ErrorActionPreference = "Stop"

function Resolve-RepoRootPath {
    param([string]$OverrideRoot)
    if (-not [string]::IsNullOrWhiteSpace($OverrideRoot)) {
        if (Test-Path -LiteralPath $OverrideRoot) {
            return (Resolve-Path -LiteralPath $OverrideRoot).Path
        }
        return $OverrideRoot
    }
    return (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
}

$ResolvedRepoRoot = Resolve-RepoRootPath -OverrideRoot $RepoRoot
$StartScript = Join-Path $ResolvedRepoRoot "scripts\start_local_swarm.ps1"

if (-not (Test-Path -LiteralPath $StartScript)) {
    [Console]::Error.WriteLine("[ERROR] Launcher script not found: $StartScript")
    exit 1
}

$ResolvedStartupDir = if ([string]::IsNullOrWhiteSpace($StartupDir)) {
    [Environment]::GetFolderPath("Startup")
} else {
    $StartupDir
}
$ShortcutPath = Join-Path $ResolvedStartupDir "$TaskName.lnk"

$TaskArgs = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$StartScript`" -Model $Model -ServerPort $ServerPort -GatewayPort $GatewayPort"

if ($DryRun) {
    Write-Output "[DRY-RUN] TaskName: $TaskName"
    Write-Output "[DRY-RUN] Trigger: AtLogOn"
    Write-Output "[DRY-RUN] Command: powershell.exe $TaskArgs"
    Write-Output "[DRY-RUN] WorkingDirectory: $ResolvedRepoRoot"
    Write-Output "[DRY-RUN] FallbackShortcut: $ShortcutPath"
    exit 0
}

if ($Unregister) {
    $removedAny = $false
    try {
        $existingTask = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        if ($null -ne $existingTask) {
            Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction Stop
            Write-Output "[OK] Unregistered Scheduled Task '$TaskName'."
            $removedAny = $true
        }
    } catch {
        [Console]::Error.WriteLine("[WARN] Could not unregister Scheduled Task '$TaskName': $_")
    }

    if (Test-Path -LiteralPath $ShortcutPath) {
        Remove-Item -LiteralPath $ShortcutPath -Force -ErrorAction Stop
        Write-Output "[OK] Removed Startup shortcut: $ShortcutPath"
        $removedAny = $true
    }

    if (-not $removedAny) {
        Write-Output "[INFO] Neither Scheduled Task '$TaskName' nor Startup shortcut existed."
    }
    exit 0
}

$registeredTask = $false
if (-not $ForceStartupFallback) {
    try {
        $action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $TaskArgs -WorkingDirectory $ResolvedRepoRoot
        $trigger = New-ScheduledTaskTrigger -AtLogOn
        $settings = New-ScheduledTaskSettingsSet `
            -AllowStartIfOnBatteries `
            -DontStopIfGoingOnBatteries `
            -ExecutionTimeLimit (New-TimeSpan -Hours 0)
        Register-ScheduledTask `
            -TaskName $TaskName `
            -Action $action `
            -Trigger $trigger `
            -Settings $settings `
            -Force `
            -ErrorAction Stop | Out-Null
        $registeredTask = $true
        Write-Output "[OK] Registered Scheduled Task '$TaskName' (AtLogOn)."
        exit 0
    } catch {
        [Console]::Error.WriteLine("[WARN] Register-ScheduledTask unavailable or requires elevation ($_); falling back to Startup folder shortcut.")
    }
}

if (-not $registeredTask) {
    try {
        if (-not (Test-Path -LiteralPath $ResolvedStartupDir)) {
            New-Item -ItemType Directory -Force -Path $ResolvedStartupDir | Out-Null
        }
        $wsh = New-Object -ComObject WScript.Shell
        $shortcut = $wsh.CreateShortcut($ShortcutPath)
        $shortcut.TargetPath = "powershell.exe"
        $shortcut.Arguments = $TaskArgs
        $shortcut.WorkingDirectory = $ResolvedRepoRoot
        $shortcut.WindowStyle = 7
        $shortcut.Description = "Cartridge Forge Local Swarm Autostart"
        $shortcut.Save()

        if (-not (Test-Path -LiteralPath $ShortcutPath)) {
            [Console]::Error.WriteLine("[ERROR] Failed to create Startup shortcut at $ShortcutPath")
            exit 1
        }
        Write-Output "[OK] Created Startup folder shortcut: $ShortcutPath"
        exit 0
    } catch {
        [Console]::Error.WriteLine("[ERROR] Startup fallback failed: $_")
        exit 1
    }
}
