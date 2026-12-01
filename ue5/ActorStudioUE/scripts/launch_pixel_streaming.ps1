<#
.SYNOPSIS
    Wrapper around launch_ps2.ps1 for ActorStudioUE Pixel Streaming 2.
.DESCRIPTION
    Forwards all parameters cleanly to ue5/ActorStudioUE/scripts/launch_ps2.ps1.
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

$TargetScript = Join-Path $PSScriptRoot 'launch_ps2.ps1'
if (-not (Test-Path $TargetScript)) {
    throw "Primary Pixel Streaming launcher not found: $TargetScript"
}

& $TargetScript @PSBoundParameters
exit $LASTEXITCODE
