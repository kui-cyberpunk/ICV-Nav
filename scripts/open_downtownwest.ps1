$ErrorActionPreference = 'Stop'
$uav = (Resolve-Path (Join-Path $PSScriptRoot '..\..\UAV')).Path
$editor = Join-Path $uav 'Unreal\UE_5.5\Engine\Binaries\Win64\UnrealEditor.exe'
$project = Join-Path $uav 'Unreal\projects\DronePractice\DronePractice.uproject'
$settings = Join-Path $uav 'AirSim\Config\settings.json'
$map = '/Game/Downtown_West/Maps/Demo_Environment'
$arguments = '"{0}" {1} -settings="{2}"' -f $project, $map, $settings
$session = Get-CimInstance Win32_Process -Filter "Name='UnrealEditor.exe'" |
    Where-Object { $_.CommandLine -like "*$arguments*" } |
    Select-Object -First 1
if ($session) {
    $editorProcess = Get-Process -Id $session.ProcessId
} else {
    $editorProcess = Start-Process -FilePath $editor -ArgumentList $arguments -PassThru
}
Write-Host 'Click Play in DowntownWest, then run scripts\run_downtownwest.bat.'
while (!$editorProcess.HasExited) {
    $listener = Get-NetTCPConnection -LocalPort 41451 -State Listen -ErrorAction SilentlyContinue
    if ($listener.OwningProcess -contains $editorProcess.Id) { exit 0 }
    if ($listener) { throw 'Port 41451 is in use by another simulator. Stop Play in that scene and reopen the navigation BAT.' }
    Start-Sleep -Seconds 1
}
throw 'The DowntownWest editor closed before AirSim started.'
