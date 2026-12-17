@echo off
chcp 65001 >nul
setlocal
set "UAV_TASK_VERSION=V4"
set "UAV_EXPERIMENT_STAGE=formal"
echo DowntownWest
echo Set the start pose and yaw in Unreal Engine, then click Play.
set "group="
set /p "group=Select a method [A/B/C/D-0/D/D+] "
set "UAV_INSTANCE_METHOD="
set "UAV_NEAR_APPROACH=0"
for %%G in (A B C D D+) do if /I "%group%"=="%%G" set "UAV_INSTANCE_METHOD=%%G"
if /I "%group%"=="D-0" set "UAV_INSTANCE_METHOD=D"
if /I "%group%"=="D" set "UAV_NEAR_APPROACH=1"
if /I "%group%"=="D+" set "UAV_NEAR_APPROACH=1"
if not defined UAV_INSTANCE_METHOD exit /b 2
echo(
call "%~dp0run_experiment.bat" ue_ego
exit /b %ERRORLEVEL%
