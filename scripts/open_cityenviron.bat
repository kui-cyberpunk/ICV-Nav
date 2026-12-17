@echo off
chcp 65001 >nul
setlocal
powershell.exe -NoProfile -Command "if ([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port -contains 41451) {exit 1}"
if errorlevel 1 (
  echo AirSim port 41451 is in use. If CityEnviron is running, use run_cityenviron.bat.
  echo Otherwise stop the other simulator and try again.
  pause
  exit /b 1
)
set "CITY=%~dp0..\..\UAV\AirSim\CityEnviron\WindowsNoEditor"
echo Wait for CityEnviron to load, then run run_cityenviron.bat.
start "" /D "%CITY%" "%CITY%\CityEnviron.exe" -windowed -ResX=960 -ResY=540 -ExecCmds="t.MaxFPS 30,sg.ViewDistanceQuality 1,sg.ShadowQuality 0,sg.PostProcessQuality 0,sg.TextureQuality 1,sg.EffectsQuality 0,sg.FoliageQuality 0" -settings="%~dp0..\configs\cityenviron_camera.json"
