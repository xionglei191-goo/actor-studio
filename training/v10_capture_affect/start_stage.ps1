param([string]$Editor = 'F:/Epic Games/UE_5.8/Engine/Binaries/Win64/UnrealEditor.exe',
      [switch]$LowMemoryReview, [string]$PreparedStage)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$origin = Join-Path $root 'ue5/ActorStudioUE'
$cache = Join-Path $root '.cache/v10-capture-affect'
$study = Join-Path $cache 'ue/ActorStudioUE'
if($PreparedStage) {
    $study = (Resolve-Path -LiteralPath $PreparedStage).Path
    if (-not (Test-Path -LiteralPath (Join-Path (Split-Path $study -Parent) 'hashes.json'))) {
        throw 'The prepared stage is missing its frozen inputs manifest'
    }
}
$project = [IO.Path]::GetFullPath((Join-Path $study 'ActorStudio.uproject'))
$running = Get-CimInstance Win32_Process -Filter "Name='UnrealEditor.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine.Contains($project) }
if ($running) {
    $running | Select-Object ProcessId
    return
}
if (-not $PreparedStage) {
    New-Item -ItemType Directory -Force -Path $study | Out-Null
    foreach ($folder in @('Content','ControlRig','Binaries','Plugins','Shaders','Source')) {
        $dest = Join-Path $study $folder
        if (-not (Test-Path -LiteralPath $dest)) {
            New-Item -ItemType Junction -Path $dest -Target (Join-Path $origin $folder) | Out-Null
        }
    }
    $config = New-Item -ItemType Directory -Force -Path (Join-Path $study 'Config')
    if ($config.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Private project needs its own Config directory' }
    Copy-Item -LiteralPath (Join-Path $origin 'ActorStudio.uproject') -Destination $study
    Get-ChildItem -LiteralPath (Join-Path $origin 'Config') -File | Copy-Item -Destination $config.FullName
    $ini = Join-Path $config.FullName 'DefaultEngine.ini'
    $cfg = [IO.File]::ReadAllText($ini).Replace('UdpPort=9765','UdpPort=19765').Replace('UdpBindAddress=0.0.0.0','UdpBindAddress=127.0.0.1').Replace('127.0.0.1:8764','127.0.0.1:19764').Replace('127.0.0.1:8888','127.0.0.1:19888').Replace('239.0.0.1:6766','239.0.0.1:19766')
    [IO.File]::WriteAllText($ini,$cfg)
    $neutral = New-Item -ItemType Directory -Force -Path (Join-Path $cache 'web')
    Copy-Item -LiteralPath (Join-Path $root 'web/neutral.json') -Destination $neutral.FullName
}
$log = Join-Path $cache 'review-ue.log'
if($PreparedStage) { $log = Join-Path $cache 'review-frozen-ue.log' }
$argsForGame = @(('"{0}"' -f $project),'/Game/Maps/L_BioFrameStudio','-game','-RenderOffScreen',
    '-ResX=800','-ResY=560','-ForceRes','-NoSound','-Unattended','-NoSplash',
    '-ExecCmds="t.IdleWhenNotForeground 0,t.MaxFPS 30,r.Streaming.PoolSize 650"',('-abslog="{0}"' -f $log))
if ($LowMemoryReview) {
    $argsForGame += '-noraytracing'
}
$instance = Start-Process -FilePath $Editor -ArgumentList $argsForGame -WindowStyle Hidden -PassThru
$instance.Id
