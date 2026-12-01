$ErrorActionPreference = 'Stop'
$studio = Split-Path -Parent $PSScriptRoot
$comfy = if ($env:ACTOR_COMFY) { $env:ACTOR_COMFY } else { 'F:\ComfyUI' }
$cache = Join-Path $studio '.cache'
$existing = Get-NetTCPConnection -State Listen -LocalPort 8216 -ErrorAction SilentlyContinue
if ($existing) {
    $node = Invoke-RestMethod -Uri 'http://127.0.0.1:8216/object_info/ActorH3Features' -TimeoutSec 8
    if (-not $node.ActorH3Features) { throw 'Port 8216 is occupied by another service.' }
    return
}
$env:ACTOR_FEATURES = Join-Path $cache 'teacher'
$paths = Join-Path $cache 'comfy-paths.yaml'
$nodeDir = (Join-Path $PSScriptRoot 'nodes').Replace('\','/')
Set-Content -LiteralPath $paths -Encoding utf8 -Value ("actor_studio:" + [Environment]::NewLine + "  custom_nodes: '$nodeDir'")
$outDir = Join-Path $cache 'comfy-output'
$userDir = Join-Path $cache 'comfy-user'
$tempDir = Join-Path $cache 'comfy-temp'
foreach ($dir in @($outDir,$userDir,$tempDir,$env:ACTOR_FEATURES)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
$options = @('-s','main.py','--listen','127.0.0.1','--port','8216','--offline','--reserve-vram','1.3',
             '--extra-model-paths-config',('"{0}"' -f $paths),'--output-directory',('"{0}"' -f $outDir),
             '--user-directory',('"{0}"' -f $userDir),'--temp-directory',('"{0}"' -f $tempDir),'--disable-all-custom-nodes',
             '--whitelist-custom-nodes','actor_features','ComfyUI-MiniMax-H3-Turbo')
$proc=Start-Process -FilePath (Join-Path $comfy '.venv312/Scripts/python.exe') -ArgumentList $options -WorkingDirectory $comfy -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $cache 'teacher.stdout.log') -RedirectStandardError (Join-Path $cache 'teacher.stderr.log')
Set-Content -LiteralPath (Join-Path $cache 'teacher.pid') -Value $proc.Id
Write-Output "Actor Studio teacher process $($proc.Id)"
