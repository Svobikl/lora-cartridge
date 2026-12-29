[CmdletBinding()]
param(
    [ValidateSet("qwen4", "qwen38", "inkling")]
    [string]$Model = "qwen4",
    [ValidateSet("auto", "seppia", "strata", "llama-cpp")]
    [string]$BackendEngine = "auto",
    [int]$ServerPort = 8181,
    [int]$GatewayPort = 8090,
    [string]$GatewayHost = "127.0.0.1",
    [switch]$DryRun,
    [switch]$Stop,
    [int]$HealthTimeoutSec = 300,
    [string]$RepoRoot = "",
    [string]$ModelPath = "",
    [string]$PythonExe = "python",
    [int]$MaxLogFiles = 10,
    [int]$ContextSize = 524288,
    [ValidateSet("auto", "dynamic", "resident", "on", "off")]
    [string]$VisionMode = "dynamic"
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

function ConvertTo-RelPosix {
    param([string]$FullPath, [string]$BaseDir)
    $normFull = $FullPath.Replace("/", "\")
    $normBase = ($BaseDir.Replace("/", "\").TrimEnd("\")) + "\"
    if ($normFull.StartsWith($normBase, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $normFull.Substring($normBase.Length).Replace("\", "/")
    }
    return $normFull.Replace("\", "/")
}

function ConvertTo-WslPath {
    param([string]$WinPath)
    $norm = $WinPath.Replace("\", "/")
    if ($norm -match '^([A-Za-z]):/(.*)$') {
        $drv = $Matches[1].ToLowerInvariant()
        $rest = $Matches[2]
        return "/mnt/$drv/$rest"
    }
    return $norm
}

function Build-LoraScaledArg {
    param(
        [string]$BaseDir,
        [string]$SuperMiniRel,
        [string]$LoraDirRel,
        [int]$MaxAdapters = 12
    )
    $items = @()
    $superMiniFull = Join-Path $BaseDir ($SuperMiniRel.Replace("/", "\"))
    if ((Test-Path -LiteralPath $superMiniFull) -or $DryRun) {
        $items += "${SuperMiniRel}:0.0"
    }

    $loraDirFull = Join-Path $BaseDir ($LoraDirRel.Replace("/", "\"))
    $czechPath = Join-Path $loraDirFull "lora-lang-cs.gguf"
    if (Test-Path -LiteralPath $czechPath) {
        $items += "${LoraDirRel}/lora-lang-cs.gguf:0.0"
    }

    $candidateIds = @(
        "lora-legal-common-law-holding-distinction",
        "lora-csp-zebra-grid-deduction",
        "lora-iac-terraform-rtl-codegen",
        "lora-spatial-symbolic-state",
        "lora-clinical-differential-reasoning",
        "lora-sec-applied-crypto-pqc",
        "lora-agent-antiloop-grounded-honesty",
        "lora-frontend-ui-ux-aesthetics",
        "lora-creative-narrative-subtext",
        "lora-code-polyglot-systems",
        "lora-code-polyglot-web-jvm",
        "lora-code-concise-diff-apply",
        "lora-code-python-multihunk",
        "lora-agent-xml-json-function-calling",
        "lora-agent-parallel-tool-dispatch",
        "lora-ni-f1-45-multi-constraint-following",
        "lora-grounding-calibrated-abstention",
        "lora-sci-stem-reasoning",
        "lora-agent-when2call-clarification",
        "lora-swe-python-backend",
        "lora-code-diff-search-replace",
        "lora-terminal-ultraterminals-agent",
        "lora-sci-terminal-agent",
        "lora-sci-algo-vectorize"
    )

    foreach ($lid in $candidateIds) {
        if ($items.Count -ge $MaxAdapters) {
            break
        }
        $lp = Join-Path $loraDirFull ($lid + ".gguf")
        if (Test-Path -LiteralPath $lp) {
            $items += "${LoraDirRel}/${lid}.gguf:0.0"
        }
    }
    return ($items -join ",")
}

function Rotate-LogFiles {
    param(
        [string]$Directory,
        [string]$Filter,
        [int]$KeepCount
    )
    if (-not (Test-Path -LiteralPath $Directory)) {
        return
    }
    $files = Get-ChildItem -LiteralPath $Directory -Filter $Filter -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTimeUtc -Descending
    if (($null -ne $files) -and ($files.Count -gt $KeepCount)) {
        $toDelete = $files | Select-Object -Skip $KeepCount
        foreach ($f in $toDelete) {
            Remove-Item -LiteralPath $f.FullName -Force -ErrorAction SilentlyContinue
        }
    }
}

function Test-PortListening {
    param([int]$Port)
    $tcp = $null
    try {
        $tcp = New-Object System.Net.Sockets.TcpClient
        $iar = $tcp.BeginConnect("127.0.0.1", $Port, $null, $null)
        $connected = $iar.AsyncWaitHandle.WaitOne(200, $false)
        if ($connected -and $tcp.Connected) {
            $tcp.EndConnect($iar)
            return $true
        }
        return $false
    } catch {
        return $false
    } finally {
        if ($null -ne $tcp) {
            $tcp.Dispose()
        }
    }
}

function Wait-HealthEndpoint {
    param(
        [string]$Url,
        [System.Diagnostics.Process]$Process,
        [int]$TimeoutSec,
        [string]$Label
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (($null -ne $Process) -and ($Process.HasExited)) {
            [Console]::Error.WriteLine("[ERROR] $Label exited prematurely with exit code $($Process.ExitCode).")
            return $false
        }
        try {
            $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
            if ($resp.StatusCode -eq 200) {
                return $true
            }
        } catch {
            Start-Sleep -Milliseconds 750
        }
    }
    [Console]::Error.WriteLine("[ERROR] Timed out waiting for $Label health at $Url after ${TimeoutSec}s.")
    return $false
}

function Stop-ProcessIfAlive {
    param([int]$ProcessId)
    if ($ProcessId -le 0) {
        return
    }
    $proc = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    if ($null -ne $proc) {
        Stop-Process -Id $ProcessId -Force -ErrorAction SilentlyContinue
        $waitDeadline = (Get-Date).AddSeconds(5)
        while ((Get-Date) -lt $waitDeadline) {
            $still = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
            if ($null -eq $still) {
                break
            }
            Start-Sleep -Milliseconds 100
        }
    }
}

function Stop-WslStrataPort {
    param([int]$Port)
    if ($Port -le 0) {
        return
    }
    try {
        $killCmd = "pkill -TERM -f 'serve\.server.*--port $Port' >/dev/null 2>&1 || true; sleep 1; pkill -TERM -f 'strata(-inkling)? .*--serve' >/dev/null 2>&1 || true"
        & wsl.exe -d Ubuntu -- bash -lc $killCmd | Out-Null
    } catch {
        # Best-effort WSL cleanup when WSL is running
    }
}

function Format-CommandArgs {
    param([string[]]$ArgList)
    $formatted = @()
    foreach ($a in $ArgList) {
        if ($a -match '[\s\|\(\)\*\\]' -and -not ($a.StartsWith('"') -and $a.EndsWith('"'))) {
            $formatted += ('"' + $a + '"')
        } else {
            $formatted += $a
        }
    }
    return ($formatted -join " ")
}

$ResolvedRepoRoot = Resolve-RepoRootPath -OverrideRoot $RepoRoot
$StateDir = Join-Path $ResolvedRepoRoot ".asw\state"
$PidFile = Join-Path $StateDir "local_swarm.pids.json"
$LogDir = Join-Path $ResolvedRepoRoot "artifacts\local_bench_logs\autostart"

if ($Stop) {
    if (-not (Test-Path -LiteralPath $PidFile)) {
        Write-Output "[INFO] No active PID lock file at $PidFile."
        exit 0
    }
    try {
        $pidData = Get-Content -LiteralPath $PidFile -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($null -ne $pidData.gateway_pid) {
            Stop-ProcessIfAlive -ProcessId ([int]$pidData.gateway_pid)
        }
        if ($null -ne $pidData.server_pid) {
            Stop-ProcessIfAlive -ProcessId ([int]$pidData.server_pid)
        }
        if (($pidData.backend_engine -eq "strata") -and ($null -ne $pidData.server_port)) {
            Stop-WslStrataPort -Port ([int]$pidData.server_port)
        }
    } catch {
        [Console]::Error.WriteLine("[WARN] Failed while parsing PID file: $_")
    } finally {
        Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    }
    Write-Output "[OK] Stopped local swarm and cleared PID lock."
    exit 0
}

if (-not [string]::IsNullOrWhiteSpace($ModelPath)) {
    if (-not (Test-Path -LiteralPath $ModelPath)) {
        [Console]::Error.WriteLine("[ERROR] Missing model file: $ModelPath")
        exit 1
    }
}

# Resolve effective backend engine ("seppia" vs "strata" vs "llama-cpp")
$SeppiaV085BinFull = Join-Path $ResolvedRepoRoot "runtime_engines\seppia-win-v085-sm86\seppia.exe"
$SeppiaWinBinFull = Join-Path $ResolvedRepoRoot "runtime_engines\seppia-win\bin\seppia.exe"
$SeppiaBinFull = if (Test-Path -LiteralPath $SeppiaV085BinFull) { $SeppiaV085BinFull } else { $SeppiaWinBinFull }
$SeppiaQ4Iq4Full = Join-Path $ResolvedRepoRoot "models\qwen4-35b-a3b-unbound-iq4xs\Qwen4-35B-A3B-Unbound-IQ4_XS-00001-of-00002.gguf"
$SeppiaQ4Iq3Full = Join-Path $ResolvedRepoRoot "models\qwen4-35b-a3b-unbound-iq3xxs\Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00001-of-00002.gguf"
$StrataQ4BinFull = Join-Path $ResolvedRepoRoot "runtime_engines\strata-q4-lite-avx-sm86\strata"
$StrataQ4UnboundTrunkFull = Join-Path $ResolvedRepoRoot "runtime_engines\strata_packs\qwen4-unbound-iq3xxs\qwen4-unbound-iq3xxs-trunk40.gguf"
$StrataQ4IstaTrunkFull = Join-Path $ResolvedRepoRoot "runtime_engines\strata_packs\qwen4-ista-iq3xxs\qwen4-ista-iq3xxs-trunk40.gguf"
$StrataQ4TrunkFull = Join-Path $ResolvedRepoRoot "runtime_engines\strata_packs\qwen4-trunk40\qwen4-35b-a3b-trunk40.gguf"
$StrataInkBinFull = Join-Path $ResolvedRepoRoot "runtime_engines\strata-inkling-avx-sm86\strata-inkling"

$ResolvedBackend = $BackendEngine
if ($BackendEngine -eq "auto") {
    if (($Model -eq "qwen4") -and [string]::IsNullOrWhiteSpace($ModelPath) -and (Test-Path -LiteralPath $SeppiaBinFull) -and ((Test-Path -LiteralPath $SeppiaQ4Iq4Full) -or (Test-Path -LiteralPath $SeppiaQ4Iq3Full))) {
        $ResolvedBackend = "seppia"
    } elseif (($Model -eq "qwen4") -and [string]::IsNullOrWhiteSpace($ModelPath) -and (Test-Path -LiteralPath $StrataQ4BinFull) -and ((Test-Path -LiteralPath $StrataQ4UnboundTrunkFull) -or (Test-Path -LiteralPath $StrataQ4IstaTrunkFull) -or (Test-Path -LiteralPath $StrataQ4TrunkFull))) {
        $ResolvedBackend = "strata"
    } elseif (($Model -eq "inkling") -and [string]::IsNullOrWhiteSpace($ModelPath) -and (Test-Path -LiteralPath $StrataInkBinFull)) {
        $ResolvedBackend = "strata"
    } else {
        $ResolvedBackend = "llama-cpp"
    }
} elseif (($BackendEngine -eq "strata") -and ($Model -eq "qwen38")) {
    [Console]::Error.WriteLine("[ERROR] Model 'qwen38' (dense qwen35 architecture) is not supported by Strata MoE engine; use -BackendEngine llama-cpp.")
    exit 1
} elseif (($BackendEngine -eq "seppia") -and ($Model -ne "qwen4")) {
    [Console]::Error.WriteLine("[ERROR] Seppia autostart profile currently targets model 'qwen4'; use -BackendEngine strata or llama-cpp for '$Model'.")
    exit 1
}

$RequiredFiles = @()
$DefaultModelRel = ""
$SuperMiniRel = ""
$LoraDirRel = ""
$SwarmIndexRel = ""
$GatewayUrlFlags = @()
$MaxLoraHotpool = 12
$BatchSize = "2048"
$UBatchSize = "512"
$ServerExtraArgs = @()
$StrataBinaryRel = ""
$StrataEngineArgs = @()
$StrataArch = ""
$StrataTokenizerRel = ""

switch ($Model) {
    "qwen4" {
        $UnboundGgufFull = Join-Path $ResolvedRepoRoot "models\qwen4-35b-a3b-unbound-iq3xxs\Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00001-of-00002.gguf"
        $IstaGgufFull = Join-Path $ResolvedRepoRoot "models\qwen4-35b-a3b-ista-iq3xxs\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
        $DefaultModelRel = if (Test-Path -LiteralPath $UnboundGgufFull) {
            "models/qwen4-35b-a3b-unbound-iq3xxs/Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00001-of-00002.gguf"
        } elseif (Test-Path -LiteralPath $IstaGgufFull) {
            "models/qwen4-35b-a3b-ista-iq3xxs/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
        } else {
            "models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
        }
        $SuperMiniRel = "runtime_swarm/super_mini_adapters/lora-super-mini-qwen4-35b-a3b.gguf"
        $LoraDirRel = "runtime_swarm/loras_qwen4_35b_a3b"
        $SwarmIndexRel = "runtime_swarm/swarm_index_qwen4.json"
        $GatewayUrlFlags = @(
            "--qwen4-url", "http://127.0.0.1:$ServerPort",
            "--qwen-url", "http://127.0.0.1:$ServerPort"
        )
        if ($ResolvedBackend -eq "strata") {
            $MaxLoraHotpool = 12
            $StrataBinaryRel = "runtime_engines/strata-q4-lite-avx-sm86/strata"
            $UseUnboundPack = Test-Path -LiteralPath $StrataQ4UnboundTrunkFull
            $UseIstaPack = (-not $UseUnboundPack) -and (Test-Path -LiteralPath $StrataQ4IstaTrunkFull)
            if ($UseUnboundPack) {
                $PackRel = "runtime_engines/strata_packs/qwen4-unbound-iq3xxs/pack"
                $TrunkRel = "runtime_engines/strata_packs/qwen4-unbound-iq3xxs/qwen4-unbound-iq3xxs-trunk40.gguf"
                $ProfRel = "runtime_engines/strata_packs/qwen4-unbound-iq3xxs/expert-profile.bin"
                $MtpRel = "runtime_engines/strata_packs/qwen4-unbound-iq3xxs/mtp-rt"
                $StrataTokenizerRel = "runtime_engines/strata_packs/qwen4-unbound-iq3xxs/pack/tokenizer"
            } elseif ($UseIstaPack) {
                $PackRel = "runtime_engines/strata_packs/qwen4-ista-iq3xxs/pack"
                $TrunkRel = "runtime_engines/strata_packs/qwen4-ista-iq3xxs/qwen4-ista-iq3xxs-trunk40.gguf"
                $ProfRel = "runtime_engines/strata_packs/qwen4-ista-iq3xxs/expert-profile.bin"
                $MtpRel = "runtime_engines/strata_packs/qwen4-ista-iq3xxs/mtp-rt"
                $StrataTokenizerRel = "runtime_engines/strata_packs/qwen4-ista-iq3xxs/pack/tokenizer"
            } else {
                $PackRel = "runtime_engines/strata_packs/qwen4-trunk40/pack"
                $TrunkRel = "runtime_engines/strata_packs/qwen4-trunk40/qwen4-35b-a3b-trunk40.gguf"
                $ProfRel = "runtime_engines/strata_packs/qwen4-trunk40/expert-profile.bin"
                $MtpRel = "runtime_engines/strata_packs/qwen4-trunk40/mtp-rt-dec7"
                $StrataTokenizerRel = "runtime_engines/strata_packs/qwen4-trunk40/pack/tokenizer"
            }
            $PleRel = "models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf"
            $MtpDenseFull = Join-Path $ResolvedRepoRoot (($MtpRel + "/dense.txt").Replace("/", "\"))
            $Dflash2Rel = if ($UseUnboundPack) {
                "runtime_engines/strata_packs/qwen4-unbound-iq3xxs/dflash2/dflash2-q4_0-sel4.pack"
            } elseif ($UseIstaPack) {
                "runtime_engines/strata_packs/qwen4-ista-iq3xxs/dflash2/dflash2-q4_0-sel4.pack"
            } else {
                ""
            }
            $Dflash2Full = if ($Dflash2Rel) { Join-Path $ResolvedRepoRoot ($Dflash2Rel.Replace("/", "\")) } else { "" }
            $DraftVocabRel = "$MtpRel/draft_vocab.bin"
            $DraftVocabFull = Join-Path $ResolvedRepoRoot ($DraftVocabRel.Replace("/", "\"))
            $UseDflash2 = ($Dflash2Full -and (Test-Path -LiteralPath $Dflash2Full) -and (Test-Path -LiteralPath $DraftVocabFull))
            $MtpSpecArgs = if ($UseDflash2) {
                @(
                    "--draft", "dflash2",
                    "--draft-model", $Dflash2Rel,
                    "--draft-tap", "block-input",
                    "--draft-fallback", "none",
                    "--mtp-draft-vocab", $DraftVocabRel,
                    "--spec", "6",
                    "--draft-conf", "0.35"
                )
            } elseif (Test-Path -LiteralPath $MtpDenseFull) {
                @("--mtp", $MtpRel, "--spec", "6")
            } else {
                @("--spec", "2")
            }
            $RequiredFiles += @(
                (Join-Path $ResolvedRepoRoot ($StrataBinaryRel.Replace("/", "\"))),
                (Join-Path $ResolvedRepoRoot ($TrunkRel.Replace("/", "\"))),
                (Join-Path $ResolvedRepoRoot ($PleRel.Replace("/", "\"))),
                (Join-Path $ResolvedRepoRoot ($ProfRel.Replace("/", "\")))
            )
            $StrataEngineArgs = @(
                "--pack", $PackRel,
                "--native", $TrunkRel,
                "--native-dense-gguf", $TrunkRel,
                "--ple-gguf", $PleRel,
                "--ple-io", "ram",
                "--expert-profile", $ProfRel,
                "--expert-cache", "auto",
                "--kv-grow",
                "--prefill", "4096",
                "--max-context", "262144",
                "--kv", "q4_0"
            ) + $MtpSpecArgs + @(
                "--vram-reserve-mib", "768"
            )
        } elseif ($ResolvedBackend -eq "seppia") {
            # Seppia RuntimeOverlayPool supports kMaxAdapters=32 (1 super-mini + 1 cs + 24 skill LoRAs = 26 mounted <= 32)
            $MaxLoraHotpool = 27
        } else {
            # AD-36: Single comma-separated -ot (RAM PLE + token_embd O(1) gather), 40/40 MoE + blk.40 MTP 100% on GPU
            $MaxLoraHotpool = 10
            $BatchSize = "1024"
            $UBatchSize = "256"
            if ([string]::IsNullOrWhiteSpace($ModelPath)) {
                $RequiredFiles += (Join-Path $ResolvedRepoRoot "models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf")
            }
            $ServerExtraArgs = @(
                "--no-mmap",
                "-ngl", "99",
                "-ctk", "q4_0",
                "-ctv", "q4_0",
                "-ot", "per_layer_token_embd.*=CPU,token_embd\.weight=CPU",
                "--spec-type", "ngram-mod",
                "--spec-ngram-size-n", "8",
                "--spec-draft-n-max", "8",
                "--spec-draft-n-min", "1",
                "-t", "12",
                "-tb", "12"
            )
        }
    }
    "qwen38" {
        $DefaultModelRel = "models/qwen3.8-27b/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf"
        $SuperMiniRel = "runtime_swarm/super_mini_adapters/lora-super-mini-qwen35.gguf"
        $LoraDirRel = "runtime_swarm/loras_qwen35"
        $SwarmIndexRel = "runtime_swarm/swarm_index.json"
        $MaxLoraHotpool = 12
        $ServerExtraArgs = @(
            "-ngl", "99",
            "-ctk", "q4_0",
            "-ctv", "q4_0",
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "3"
        )
        $GatewayUrlFlags = @(
            "--qwen-url", "http://127.0.0.1:$ServerPort"
        )
    }
    "inkling" {
        $DefaultModelRel = "models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
        $SuperMiniRel = "runtime_swarm/super_mini_adapters/lora-super-mini-inkling2.gguf"
        $LoraDirRel = "runtime_swarm/loras_inkling2"
        $SwarmIndexRel = "runtime_swarm/swarm_index.json"
        $DraftRel = "models/inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf"
        $DraftFull = Join-Path $ResolvedRepoRoot ($DraftRel.Replace("/", "\"))
        $TemplateRel = "runtime_swarm/inkling_cured.jinja"
        $TemplateFull = Join-Path $ResolvedRepoRoot ($TemplateRel.Replace("/", "\"))
        $RequiredFiles += $DraftFull
        $GatewayUrlFlags = @(
            "--inkling-url", "http://127.0.0.1:$ServerPort"
        )
        if ($ResolvedBackend -eq "strata") {
            $MaxLoraHotpool = 12
            $StrataArch = "inkling2_loop"
            $StrataBinaryRel = "runtime_engines/strata-inkling-avx-sm86/strata-inkling"
            $StrataTokenizerRel = "runtime_engines/strata_packs/inkling-tokenizer"
            $RequiredFiles += (Join-Path $ResolvedRepoRoot ($StrataBinaryRel.Replace("/", "\")))
            $StrataEngineArgs = @(
                "--native", $DefaultModelRel,
                "--dspark", $DraftRel,
                "--max-context", "262144",
                "--parallel", "1",
                "--kv", "auto",
                "--vram-reserve-mib", "768"
            )
        } else {
            $MaxLoraHotpool = 12
            $ServerExtraArgs = @(
                "-ngl", "99",
                "-ctk", "q4_0",
                "-ctv", "q4_0",
                "-md", $DraftRel,
                "--spec-draft-n-max", "4"
            )
            if (Test-Path -LiteralPath $TemplateFull) {
                $ServerExtraArgs += @("--chat-template-file", $TemplateRel)
            }
        }
    }
}

$EffectiveModelFull = if ([string]::IsNullOrWhiteSpace($ModelPath)) {
    Join-Path $ResolvedRepoRoot ($DefaultModelRel.Replace("/", "\"))
} else {
    $ModelPath
}
$EffectiveModelArg = ConvertTo-RelPosix -FullPath $EffectiveModelFull -BaseDir $ResolvedRepoRoot
$SwarmIndexFull = Join-Path $ResolvedRepoRoot ($SwarmIndexRel.Replace("/", "\"))
$RequiredFiles += $SwarmIndexFull

$LoraScaledArg = Build-LoraScaledArg -BaseDir $ResolvedRepoRoot -SuperMiniRel $SuperMiniRel -LoraDirRel $LoraDirRel -MaxAdapters $MaxLoraHotpool
if ([string]::IsNullOrWhiteSpace($LoraScaledArg)) {
    [Console]::Error.WriteLine("[ERROR] No LoRA adapters resolved for model '$Model'.")
    exit 1
}

$EngineRel = ""
$EngineFull = ""
$ServerArgs = @()

if ($ResolvedBackend -eq "seppia") {
    $EngineFull = $SeppiaBinFull
    $EngineRel = ConvertTo-RelPosix -FullPath $EngineFull -BaseDir $ResolvedRepoRoot
    $SeppiaModelFull = if (-not [string]::IsNullOrWhiteSpace($ModelPath)) {
        $EffectiveModelFull
    } elseif (Test-Path -LiteralPath $SeppiaQ4Iq4Full) {
        $SeppiaQ4Iq4Full
    } else {
        $SeppiaQ4Iq3Full
    }
    $SeppiaKvDiskDir = Join-Path $StateDir "seppia_kv_cartridges"
    $SeppiaDFlash2Dir = Join-Path $ResolvedRepoRoot "models\qwen4-35b-a3b-dflash2-hf"
    $RequiredFiles += @($EngineFull, $SeppiaModelFull)
    $SeppiaCtx = $ContextSize
    if ((-not $DryRun) -and ($SeppiaCtx -gt 262144)) {
        try {
            $freeMibRaw = (& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
            $freeMib = 0
            if ([int]::TryParse(($freeMibRaw -replace '[^\d]', ''), [ref]$freeMib)) {
                if (($SeppiaCtx -ge 524288) -and ($freeMib -lt 17500)) {
                    $SeppiaCtx = if ($freeMib -ge 14500) { 393216 } else { 262144 }
                    Write-Host "[INFO] Free VRAM is ${freeMib} MiB (< 17500 MiB needed for 512K); stepping Seppia --ctx down to ${SeppiaCtx}." -ForegroundColor Yellow
                } elseif (($SeppiaCtx -ge 393216) -and ($freeMib -lt 14500)) {
                    $SeppiaCtx = 262144
                    Write-Host "[INFO] Free VRAM is ${freeMib} MiB (< 14500 MiB needed for 384K); stepping Seppia --ctx down to ${SeppiaCtx}." -ForegroundColor Yellow
                }
            }
        } catch {}
    }
    $SeppiaModelDir = Split-Path -Parent $SeppiaModelFull
    $SeppiaMmprojQ8 = Join-Path $SeppiaModelDir "mmproj-Q8_0.gguf"
    $SeppiaMmprojBf16 = Join-Path $SeppiaModelDir "mmproj-BF16.gguf"
    $SeppiaMmprojFull = if (Test-Path -LiteralPath $SeppiaMmprojQ8 -PathType Leaf) {
        $SeppiaMmprojQ8
    } elseif (Test-Path -LiteralPath $SeppiaMmprojBf16 -PathType Leaf) {
        $SeppiaMmprojBf16
    } else {
        ""
    }
    $UseSeppiaVision = ($VisionMode -ne "off") -and (-not [string]::IsNullOrWhiteSpace($SeppiaMmprojFull))
    $SeppiaQuantArg = if ($UseSeppiaVision) { "kv=seal42,drafter=int4,vision=auto" } else { "kv=seal42,drafter=int4" }
    $ServerArgs = @(
        "serve", $SeppiaModelFull,
        "--host", "127.0.0.1",
        "--port", "$ServerPort",
        "--vram-budget", "17.5gb",
        "--ple-io", "ram",
        "--kv-host-budget", "off",
        "--max-batch", "1",
        "--checkpoint-slots", "0",
        "--cache-isolation", "global",
        "--kv-disk", $SeppiaKvDiskDir,
        "--min-park-tokens", "128",
        "--ctx", "$SeppiaCtx",
        "--quant", $SeppiaQuantArg,
        "--spill-mode", "gpu",
        "--kv-grow", "on",
        "--cuda-graphs", "on"
    )
    if ($UseSeppiaVision) {
        $ServerArgs += @("--vision", $VisionMode, "--vision-path", $SeppiaMmprojFull)
    }
    if (Test-Path -LiteralPath (Join-Path $SeppiaDFlash2Dir "model.safetensors")) {
        $ServerArgs += @("--drafter", "hybrid", "--drafter-path", $SeppiaDFlash2Dir)
    } else {
        $ServerArgs += @("--drafter", "mtp")
    }
} elseif ($ResolvedBackend -eq "strata") {
    $EngineRel = $StrataBinaryRel
    $StrataEngineArgs += @("--lora-scaled", $LoraScaledArg)
    $ServerArgs = @("--serve", "--port", "$ServerPort") + $StrataEngineArgs
} else {
    $EngineRel = "runtime_engines/llama-cpp-cuda/llama-server.exe"
    $EngineFull = Join-Path $ResolvedRepoRoot ($EngineRel.Replace("/", "\"))
    $RequiredFiles += @($EngineFull, $EffectiveModelFull)
    $ServerArgs = @(
        "-m", $EffectiveModelArg,
        "--host", "127.0.0.1",
        "--port", "$ServerPort",
        "--jinja",
        "-c", "262144",
        "-np", "1",
        "-fa", "on",
        "-b", $BatchSize,
        "-ub", $UBatchSize
    ) + $ServerExtraArgs + @(
        "--lora-scaled", $LoraScaledArg
    )
}

$StrataLoraScale = if (($Model -eq "qwen4") -and ((Test-Path -LiteralPath $StrataQ4UnboundTrunkFull) -or (Test-Path -LiteralPath $StrataQ4IstaTrunkFull) -or ($ResolvedBackend -eq "seppia"))) { "0.08" } else { "0.12" }
$GatewayLoraScaleFlags = if ($ResolvedBackend -in @("strata", "seppia")) { @("--lora-scale", $StrataLoraScale) } else { @() }
$GatewayArgs = @(
    "-u",
    "-m", "cartridge_forge.cli",
    "serve-gateway",
    "--swarm-index", $SwarmIndexRel,
    "--backend-engine", $ResolvedBackend
) + $GatewayLoraScaleFlags + $GatewayUrlFlags + @(
    "--host", $GatewayHost,
    "--port", "$GatewayPort"
)

if ($DryRun) {
    $srvCmdStr = "$EngineRel " + (Format-CommandArgs -ArgList $ServerArgs)
    $gwCmdStr = "$PythonExe " + (Format-CommandArgs -ArgList $GatewayArgs)
    Write-Output "[DRY-RUN] RepoRoot: $ResolvedRepoRoot"
    Write-Output "[DRY-RUN] Model: $Model"
    Write-Output "[DRY-RUN] BackendEngine: $ResolvedBackend"
    Write-Output "[DRY-RUN] ServerCmd: $srvCmdStr"
    if ($ResolvedBackend -eq "seppia") {
        Write-Output "[DRY-RUN] SeppiaLoraOverlay: $LoraScaledArg"
    }
    Write-Output "[DRY-RUN] GatewayCmd: $gwCmdStr"
    Write-Output "[DRY-RUN] ServerHealth: http://127.0.0.1:$ServerPort/health"
    Write-Output "[DRY-RUN] GatewayHealth: http://127.0.0.1:$GatewayPort/health"
    exit 0
}

foreach ($reqFile in $RequiredFiles) {
    if (-not (Test-Path -LiteralPath $reqFile)) {
        [Console]::Error.WriteLine("[ERROR] Required file not found: $reqFile")
        exit 1
    }
}

if (Test-Path -LiteralPath $PidFile) {
    $lockActive = $false
    try {
        $existing = Get-Content -LiteralPath $PidFile -Raw -Encoding UTF8 | ConvertFrom-Json
        foreach ($pVal in @($existing.server_pid, $existing.gateway_pid)) {
            if (($null -ne $pVal) -and ([int]$pVal -gt 0)) {
                $alive = Get-Process -Id ([int]$pVal) -ErrorAction SilentlyContinue
                if ($null -ne $alive) {
                    $lockActive = $true
                }
            }
        }
    } catch {
        $lockActive = $false
    }
    if ($lockActive) {
        [Console]::Error.WriteLine("[ERROR] Active local swarm PID lock detected at $PidFile. Run with -Stop first.")
        exit 1
    }
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
}

if (Test-PortListening -Port $ServerPort) {
    [Console]::Error.WriteLine("[ERROR] Server port $ServerPort is already listening on 127.0.0.1.")
    exit 1
}
if (Test-PortListening -Port $GatewayPort) {
    [Console]::Error.WriteLine("[ERROR] Gateway port $GatewayPort is already listening on 127.0.0.1.")
    exit 1
}

New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

Rotate-LogFiles -Directory $LogDir -Filter "engine_server_*.out.log" -KeepCount $MaxLogFiles
Rotate-LogFiles -Directory $LogDir -Filter "engine_server_*.err.log" -KeepCount $MaxLogFiles
Rotate-LogFiles -Directory $LogDir -Filter "llama_server_*.out.log" -KeepCount $MaxLogFiles
Rotate-LogFiles -Directory $LogDir -Filter "llama_server_*.err.log" -KeepCount $MaxLogFiles
Rotate-LogFiles -Directory $LogDir -Filter "swarm_gateway_*.out.log" -KeepCount $MaxLogFiles
Rotate-LogFiles -Directory $LogDir -Filter "swarm_gateway_*.err.log" -KeepCount $MaxLogFiles

$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$SrvOutLog = Join-Path $LogDir "engine_server_${ts}.out.log"
$SrvErrLog = Join-Path $LogDir "engine_server_${ts}.err.log"
$GwOutLog = Join-Path $LogDir "swarm_gateway_${ts}.out.log"
$GwErrLog = Join-Path $LogDir "swarm_gateway_${ts}.err.log"

$srvProc = $null
$gwProc = $null
$prevPythonPath = $env:PYTHONPATH
$prevSeppiaPin = $env:SEPPIA_HOST_PIN_LIMIT_MB
$prevSeppiaOverlay = $env:SEPPIA_LORA_OVERLAY

try {
    if ($ResolvedBackend -eq "seppia") {
        $SeppiaKvDiskDir = Join-Path $StateDir "seppia_kv_cartridges"
        New-Item -ItemType Directory -Force -Path $SeppiaKvDiskDir | Out-Null
        $env:SEPPIA_HOST_PIN_LIMIT_MB = "32000"
        $env:SEPPIA_LORA_OVERLAY = $LoraScaledArg
        $srvArgStr = Format-CommandArgs -ArgList $ServerArgs
        $srvProc = Start-Process -FilePath $EngineFull `
            -ArgumentList $srvArgStr `
            -WorkingDirectory $ResolvedRepoRoot `
            -RedirectStandardOutput $SrvOutLog `
            -RedirectStandardError $SrvErrLog `
            -WindowStyle Hidden `
            -PassThru
    } elseif ($ResolvedBackend -eq "strata") {
        $WslRepoRoot = ConvertTo-WslPath -WinPath $ResolvedRepoRoot
        $StrataCfgWin = Join-Path $StateDir "strata_autostart_${Model}_${ServerPort}.json"
        $StrataCfgWsl = ConvertTo-WslPath -WinPath $StrataCfgWin
        $StrataEngLogWsl = ConvertTo-WslPath -WinPath (Join-Path $LogDir "strata_engine_${ts}.log")

        $cfgObj = [ordered]@{
            exe = "$WslRepoRoot/$StrataBinaryRel"
            log = $StrataEngLogWsl
            drafting = "manual"
            args = $StrataEngineArgs
            gpu = @(0)
            env = @{
                CUDA_DEVICE_ORDER = "PCI_BUS_ID"
            }
        }
        if (-not [string]::IsNullOrWhiteSpace($StrataArch)) {
            $cfgObj["arch"] = $StrataArch
        }
        $cfgJson = $cfgObj | ConvertTo-Json -Depth 10
        [System.IO.File]::WriteAllText($StrataCfgWin, $cfgJson, (New-Object System.Text.UTF8Encoding($false)))

        $tokClause = ""
        if (-not [string]::IsNullOrWhiteSpace($StrataTokenizerRel)) {
            $tokClause = " --tokenizer '$WslRepoRoot/$StrataTokenizerRel'"
        }
        $LauncherWin = Join-Path $StateDir "strata_autostart_${Model}_${ServerPort}.sh"
        $LauncherWsl = ConvertTo-WslPath -WinPath $LauncherWin
        $launcherLines = @(
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "ulimit -l unlimited 2>/dev/null || true",
            "cd '$WslRepoRoot'",
            "USER_HOME=""`$(getent passwd 1000 | cut -d: -f6 || echo `$HOME)""",
            "export LD_LIBRARY_PATH=""`${USER_HOME}/.local/mamba/envs/cuda126/lib:`${LD_LIBRARY_PATH:-}""",
            "PYBIN=""`${USER_HOME}/.venvs/czech-sft/bin/python""",
            "if [ ! -x ""`$PYBIN"" ]; then PYBIN=python3; fi",
            "export PYTHONPATH='$WslRepoRoot/runtime_engines/strata-src/terminal'",
            "exec ""`$PYBIN"" -m serve.server --engine strata --config '$StrataCfgWsl' --host 127.0.0.1 --port $ServerPort --no-api-key$tokClause"
        )
        $launcherContent = ($launcherLines -join "`n") + "`n"
        [System.IO.File]::WriteAllText($LauncherWin, $launcherContent, (New-Object System.Text.UTF8Encoding($false)))

        $srvProc = Start-Process -FilePath "wsl.exe" `
            -ArgumentList "-d Ubuntu -u root -- bash ""$LauncherWsl""" `
            -WorkingDirectory $ResolvedRepoRoot `
            -RedirectStandardOutput $SrvOutLog `
            -RedirectStandardError $SrvErrLog `
            -WindowStyle Hidden `
            -PassThru
    } else {
        $srvArgStr = Format-CommandArgs -ArgList $ServerArgs
        $srvProc = Start-Process -FilePath $EngineFull `
            -ArgumentList $srvArgStr `
            -WorkingDirectory $ResolvedRepoRoot `
            -RedirectStandardOutput $SrvOutLog `
            -RedirectStandardError $SrvErrLog `
            -WindowStyle Hidden `
            -PassThru
    }

    $srvHealthy = Wait-HealthEndpoint `
        -Url "http://127.0.0.1:$ServerPort/health" `
        -Process $srvProc `
        -TimeoutSec $HealthTimeoutSec `
        -Label "$ResolvedBackend-server"
    if (-not $srvHealthy) {
        throw "$ResolvedBackend-server failed healthcheck on port $ServerPort."
    }

    $env:PYTHONPATH = Join-Path $ResolvedRepoRoot "src"
    $gwArgStr = Format-CommandArgs -ArgList $GatewayArgs
    $GwPythonExe = $PythonExe
    try {
        $resolvedPy = (Get-Command $PythonExe -ErrorAction Stop).Source
        $candidatePyw = Join-Path (Split-Path -Parent $resolvedPy) "pythonw.exe"
        if (Test-Path -LiteralPath $candidatePyw) {
            $GwPythonExe = $candidatePyw
        }
    } catch {}
    $gwProc = Start-Process -FilePath $GwPythonExe `
        -ArgumentList $gwArgStr `
        -WorkingDirectory $ResolvedRepoRoot `
        -RedirectStandardOutput $GwOutLog `
        -RedirectStandardError $GwErrLog `
        -PassThru

    $gwTimeout = [Math]::Max(180, $HealthTimeoutSec)
    $gwHealthy = Wait-HealthEndpoint `
        -Url "http://127.0.0.1:$GatewayPort/health" `
        -Process $gwProc `
        -TimeoutSec $gwTimeout `
        -Label "SwarmGateway"
    if (-not $gwHealthy) {
        throw "SwarmGateway failed healthcheck on port $GatewayPort."
    }
    if ($srvProc.HasExited) {
        throw "$ResolvedBackend-server exited unexpectedly while SwarmGateway was starting."
    }

    $pidPayload = @{
        model = $Model
        backend_engine = $ResolvedBackend
        server_pid = [int]$srvProc.Id
        gateway_pid = [int]$gwProc.Id
        server_port = $ServerPort
        gateway_port = $GatewayPort
        started_at_utc = (Get-Date).ToUniversalTime().ToString("o")
        server_log = ConvertTo-RelPosix -FullPath $SrvErrLog -BaseDir $ResolvedRepoRoot
        gateway_log = ConvertTo-RelPosix -FullPath $GwErrLog -BaseDir $ResolvedRepoRoot
    }
    $pidJson = $pidPayload | ConvertTo-Json -Depth 10
    [System.IO.File]::WriteAllText($PidFile, $pidJson, (New-Object System.Text.UTF8Encoding($false)))

    $statusPayload = @{
        status = "HEALTHY"
        model = $Model
        backend_engine = $ResolvedBackend
        server_pid = [int]$srvProc.Id
        gateway_pid = [int]$gwProc.Id
        server_url = "http://127.0.0.1:$ServerPort"
        gateway_url = "http://127.0.0.1:$GatewayPort"
        pid_file = ConvertTo-RelPosix -FullPath $PidFile -BaseDir $ResolvedRepoRoot
    }
    Write-Output ($statusPayload | ConvertTo-Json -Depth 10 -Compress)
    exit 0
} catch {
    [Console]::Error.WriteLine("[ERROR] Startup failed: $_")
    if ($null -ne $gwProc) {
        Stop-ProcessIfAlive -ProcessId ([int]$gwProc.Id)
    }
    if ($null -ne $srvProc) {
        Stop-ProcessIfAlive -ProcessId ([int]$srvProc.Id)
    }
    if ($ResolvedBackend -eq "strata") {
        Stop-WslStrataPort -Port $ServerPort
    }
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    exit 1
} finally {
    $env:PYTHONPATH = $prevPythonPath
    $env:SEPPIA_HOST_PIN_LIMIT_MB = $prevSeppiaPin
    $env:SEPPIA_LORA_OVERLAY = $prevSeppiaOverlay
}
