<#
.SYNOPSIS
    Launch ActorStudioUE with UE5.6+ Pixel Streaming 2 (H.264 NVENC) for RTX 4070 12 GB.
.DESCRIPTION
    Supports desktop (1920x1080, 4000-8000 kbps) and mobile (720x1280, 2000-4000 kbps) presets,
    performs RTX 4070 12 GB VRAM contention checks against ports :8010 and :8743, optionally starts
    the UE5 SignallingWebServer on port 8888, and supports -DryRun when UE5 is not yet installed.
#>
[CmdletBinding()]
param(
    [ValidateSet('desktop', 'mobile')]
    [string]$Preset = 'desktop',

    [ValidateRange(1, 65535)]
    [int]$SignallingPort = 8888,

    [string]$SignallingHost = '127.0.0.1',

    [string]$UE5EditorPath = '',

    [string]$Map = '/Game/Maps/L_BioFrameStudio',

    [switch]$StartSignalling,

    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$UProjectPath = Join-Path $ProjectRoot 'ActorStudio.uproject'

# Preset resolution & bitrate budget (kbps / bps)
if ($Preset -eq 'desktop') {
    $ResX = 1920
    $ResY = 1080
    $MinBitrateKbps = 4000
    $TargetBitrateKbps = 6000
    $MaxBitrateKbps = 8000
} else {
    $ResX = 720
    $ResY = 1280
    $MinBitrateKbps = 2000
    $TargetBitrateKbps = 3000
    $MaxBitrateKbps = 4000
}

$MinBitrateBps = $MinBitrateKbps * 1000
$TargetBitrateBps = $TargetBitrateKbps * 1000
$MaxBitrateBps = $MaxBitrateKbps * 1000

function Test-LocalPortListening {
    param([int]$Port)
    try {
        if (Get-Command Get-NetTCPConnection -ErrorAction SilentlyContinue) {
            $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
            if ($conn) { return $true }
        }
    } catch {
        # Fallback to TcpClient probe below.
    }
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $iar = $client.BeginConnect('127.0.0.1', $Port, $null, $null)
        $wait = $iar.AsyncWaitHandle.WaitOne(150, $false)
        if ($wait -and $client.Connected) {
            $client.EndConnect($iar)
            return $true
        }
        return $false
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

function Resolve-UE5Editor {
    param([string]$ExplicitPath)
    if ($ExplicitPath -and (Test-Path $ExplicitPath)) {
        return (Resolve-Path $ExplicitPath).Path
    }
    $candidates = @(
        'F:\Epic Games\UE_5.8\Engine\Binaries\Win64\UnrealEditor.exe',
        'F:\UE_5.8\Engine\Binaries\Win64\UnrealEditor.exe',
        'F:\Epic Games\UE_5.7\Engine\Binaries\Win64\UnrealEditor.exe',
        'F:\UE_5.7\Engine\Binaries\Win64\UnrealEditor.exe',
        'F:\UE_5.6\Engine\Binaries\Win64\UnrealEditor.exe',
        'F:\Epic Games\UE_5.6\Engine\Binaries\Win64\UnrealEditor.exe',
        'C:\Program Files\Epic Games\UE_5.8\Engine\Binaries\Win64\UnrealEditor.exe',
        'C:\Program Files\Epic Games\UE_5.6\Engine\Binaries\Win64\UnrealEditor.exe'
    )
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            return $candidate
        }
    }
    return $null
}

function Resolve-SignallingScript {
    param([string]$EditorExePath)
    if (-not $EditorExePath) { return $null }
    $engineDir = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $EditorExePath))
    $candidates = @(
        (Join-Path $engineDir 'Plugins\Media\PixelStreaming2\Resources\WebServers\SignallingWebServer\dist\index.js'),
        (Join-Path $engineDir 'Plugins\Media\PixelStreaming2\Resources\WebServers\SignallingWebServer\platform_scripts\cmd\Start_SignallingServer.ps1'),
        (Join-Path $engineDir 'Samples\PixelStreaming\WebServers\SignallingWebServer\platform_scripts\cmd\Start_SignallingServer.ps1'),
        (Join-Path $engineDir 'Plugins\Media\PixelStreaming\Resources\WebServers\SignallingWebServer\platform_scripts\cmd\Start_SignallingServer.ps1')
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    return $null
}

# 1. RTX 4070 12 GB VRAM budget check (:8010 LiveTalking-OpenAI & :8743 Qwen3-TTS)
$BusyServices = @()
if (Test-LocalPortListening -Port 8010) {
    $BusyServices += '127.0.0.1:8010 (LiveTalking-OpenAI)'
}
if (Test-LocalPortListening -Port 8743) {
    $BusyServices += '127.0.0.1:8743 (Qwen3-TTS)'
}

$VramSummary = 'nvidia-smi unavailable'
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    try {
        $smiLine = (& nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
        if ($smiLine) {
            $parts = $smiLine -split ','
            if ($parts.Count -ge 3) {
                $gpuName = $parts[0].Trim()
                $usedMiB = [int]$parts[1].Trim()
                $totalMiB = [int]$parts[2].Trim()
                $freeMiB = $totalMiB - $usedMiB
                $VramSummary = "$gpuName ($usedMiB / $totalMiB MiB used, $freeMiB MiB free)"
                if ($freeMiB -lt 5500) {
                    Write-Warning "RTX 4070 12 GB VRAM headroom is low ($freeMiB MiB free). UE5 Lumen + Pixel Streaming 2 H264 NVENC recommends >= 5,500 MiB free. Stop redundant GPU services (:8010/:8743) if OOM occurs."
                }
            }
        }
    } catch {
        # Keep non-fatal VRAM summary.
    }
}

if ($BusyServices.Count -gt 0) {
    Write-Warning ("RTX 4070 12 GB VRAM budget notice: active GPU service(s) detected on {0}. Stop unused services (:8010/:8743) or use single-instance TTS before running UE5 Lumen + Pixel Streaming 2." -f ($BusyServices -join ', '))
}

# 2. Resolve UE5 Editor & Signalling URLs (player on $SignallingPort, UE5 streamer on $StreamerPort)
$ResolvedEditor = Resolve-UE5Editor -ExplicitPath $UE5EditorPath
$DisplayEditor = if ($ResolvedEditor) { $ResolvedEditor } elseif ($UE5EditorPath) { $UE5EditorPath } else { 'F:\Epic Games\UE_5.8\Engine\Binaries\Win64\UnrealEditor.exe' }
$StreamerPort = if ($SignallingPort -lt 65535) { $SignallingPort + 1 } else { $SignallingPort - 1 }
$PlayerUrl = "ws://${SignallingHost}:${SignallingPort}"
$SignallingUrl = "ws://${SignallingHost}:${StreamerPort}"

$UEArgs = @(
    "`"$UProjectPath`"",
    $Map,
    '-game',
    '-RenderOffScreen',
    '-AudioMixer',
    "-PixelStreamingURL=$SignallingUrl",
    '-PixelStreamingEncoderCodec=H264',
    "-PixelStreamingEncoderMinBitrate=$MinBitrateBps",
    "-PixelStreamingEncoderTargetBitrate=$TargetBitrateBps",
    "-PixelStreamingEncoderMaxBitrate=$MaxBitrateBps",
    "-ResX=$ResX",
    "-ResY=$ResY",
    '-ExecCmds="r.Streaming.PoolSize 2500"'
)

$SignallingScript = Resolve-SignallingScript -EditorExePath $ResolvedEditor

Write-Host "=== ActorStudioUE Pixel Streaming 2 Launch Plan ==="
Write-Host "Preset          : $Preset (${ResX}x${ResY}, ${MinBitrateKbps}-${MaxBitrateKbps} kbps, target ${TargetBitrateKbps} kbps)"
Write-Host "Signalling URL  : $SignallingUrl"
Write-Host "Project         : $UProjectPath"
Write-Host "UE5 Editor      : $DisplayEditor"
Write-Host "GPU / VRAM      : $VramSummary"
Write-Host "Command         : `"$DisplayEditor`" $($UEArgs -join ' ')"

if ($DryRun) {
    if ($StartSignalling) {
        $sigDisplay = if ($SignallingScript) { $SignallingScript } else { 'F:\UE_5.6\Engine\Plugins\Media\PixelStreaming2\Resources\WebServers\SignallingWebServer\platform_scripts\cmd\Start_SignallingServer.ps1' }
        Write-Host "Signalling (Dry): powershell -ExecutionPolicy Bypass -File `"$sigDisplay`" --HttpPort 80 --StreamerPort 8889 --PlayerPort $SignallingPort"
    }
    Write-Host "[DryRun] Validation complete. No processes started."
    exit 0
}

if (-not (Test-Path $UProjectPath)) {
    throw "ActorStudio.uproject not found at $UProjectPath"
}

if (-not $ResolvedEditor) {
    throw "UnrealEditor.exe not found. Pass -UE5EditorPath 'F:\UE_5.6\Engine\Binaries\Win64\UnrealEditor.exe' or run with -DryRun. See ue5/ActorStudioUE/README_UE5_SETUP.md."
}

if ($StartSignalling) {
    if (-not $SignallingScript) {
        throw "UE5 SignallingWebServer startup script was not found under engine directory for $ResolvedEditor. Start SignallingWebServer manually on player port $SignallingPort / streamer port $StreamerPort."
    }
    Write-Host "Starting UE5 SignallingWebServer (player=$SignallingPort, streamer=$StreamerPort)..."
    if ($SignallingScript.EndsWith('.js')) {
        $wsWorkDir = Split-Path -Parent (Split-Path -Parent $SignallingScript)
        $wwwDir = Join-Path $wsWorkDir 'www'
        Start-Process -FilePath 'node.exe' -WorkingDirectory $wsWorkDir -ArgumentList @(
            "`"$SignallingScript`"",
            '--serve',
            '--http_root', "`"$wwwDir`"",
            '--player_port', "$SignallingPort",
            '--streamer_port', "$StreamerPort",
            '--sfu_port', "$($StreamerPort + 1)"
        ) -WindowStyle Minimized | Out-Null
    } else {
        Start-Process -FilePath 'powershell.exe' -ArgumentList @(
            '-NoProfile',
            '-ExecutionPolicy', 'Bypass',
            '-File', $SignallingScript,
            '--PlayerPort', "$SignallingPort",
            '--StreamerPort', "$StreamerPort"
        ) -WindowStyle Minimized | Out-Null
    }
    Start-Sleep -Seconds 2
}

Write-Host "Launching ActorStudioUE Pixel Streaming 2 ($Preset)..."
$proc = Start-Process -FilePath $ResolvedEditor -ArgumentList $UEArgs -PassThru
Write-Host "ActorStudioUE started (PID=$($proc.Id)). Open http://127.0.0.1:8764/?view=detail and switch #render-mode to ue5-ps2."
