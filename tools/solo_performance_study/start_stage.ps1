param(
    [ValidateSet('solo-performance-20261130', 'h3-affect-round8-20261130')]
    [string]$Study = 'solo-performance-20261130'
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$origin = Join-Path $root 'ue5/ActorStudioUE'
$work = Join-Path (Join-Path $root '.cache') $Study
$portPrefix = if ($Study -eq 'h3-affect-round8-20261130') { '27' } else { '26' }
$projectDir = Join-Path $work 'ue/ActorStudioUE'
$project = [IO.Path]::GetFullPath((Join-Path $projectDir 'ActorStudio.uproject'))
$existing = Get-CimInstance Win32_Process -Filter "Name='UnrealEditor.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine.Contains($project) }
if ($existing) { $existing | Select-Object ProcessId; return }
New-Item -ItemType Directory -Force -Path $projectDir | Out-Null
foreach ($name in 'Content','ControlRig','Plugins','Binaries','Shaders','Source') {
    $j = Join-Path $projectDir $name
    if (!(Test-Path -LiteralPath $j)) {
        New-Item -ItemType Junction -Path $j -Target (Join-Path $origin $name) | Out-Null
    }
}
$cfg = New-Item -ItemType Directory -Force -Path (Join-Path $projectDir 'Config')
if ($cfg.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Expected independent Config directory' }
Copy-Item -LiteralPath (Join-Path $origin 'ActorStudio.uproject') -Destination $projectDir
Get-ChildItem -File -LiteralPath (Join-Path $origin 'Config') | Copy-Item -Destination $cfg.FullName
$ini = Join-Path $cfg.FullName 'DefaultEngine.ini'
$settings = [IO.File]::ReadAllText($ini).Replace('UdpPort=9765',"UdpPort=${portPrefix}765").Replace('UdpBindAddress=0.0.0.0','UdpBindAddress=127.0.0.1').Replace('127.0.0.1:8764',"127.0.0.1:${portPrefix}764").Replace('127.0.0.1:8888',"127.0.0.1:${portPrefix}888").Replace('239.0.0.1:6766',"239.0.0.1:${portPrefix}766")
$settings = $settings.Replace('RemoteExecutionMulticastTtl=0',"RemoteExecutionMulticastTtl=0`nbRunPipInstallOnStartup=False")
if ($Study -eq 'h3-affect-round8-20261130') {
    # The private review renderer hit a GPU page fault in CullPerPageDrawCommandsCs on its first frame.
    $settings = $settings.Replace('r.Shadow.Virtual.Enable=1','r.Shadow.Virtual.Enable=0')
}
[IO.File]::WriteAllText($ini,$settings)
$web = New-Item -ItemType Directory -Force -Path (Join-Path $work 'web')
Copy-Item -LiteralPath (Join-Path $root 'web/neutral.json') -Destination $web.FullName
$argsForGame = @(('"{0}"' -f $project),'/Game/Maps/L_BioFrameStudio','-game','-RenderOffScreen',
    '-ResX=960','-ResY=540','-ForceRes','-NoSound','-Unattended','-NoSplash','-noraytracing',
    '-ExecCmds="t.IdleWhenNotForeground 0,t.MaxFPS 30,r.Streaming.PoolSize 650"',('-abslog="{0}"' -f (Join-Path $work 'ue.log')))
$ue = Start-Process -FilePath 'F:/Epic Games/UE_5.8/Engine/Binaries/Win64/UnrealEditor.exe' -ArgumentList $argsForGame -WindowStyle Hidden -PassThru
$ue.Id
