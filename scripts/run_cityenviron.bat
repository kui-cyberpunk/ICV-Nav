@echo off
chcp 65001 >nul
setlocal
set "UAV_TASK_VERSION=CityV1"
set "UAV_EXPERIMENT_STAGE=cross"
echo CityEnviron transfer experiment
echo Keep the simulator running after launching open_cityenviron.bat.
echo A uses a single candidate. D runs the full method.
set "group="
set /p "group=Select a method [A/D] "
set "UAV_INSTANCE_METHOD="
if /I "%group%"=="A" (
  set "UAV_INSTANCE_METHOD=A"
  set "UAV_NEAR_APPROACH=0"
)
if /I "%group%"=="D" (
  set "UAV_INSTANCE_METHOD=D"
  set "UAV_NEAR_APPROACH=1"
)
if not defined UAV_INSTANCE_METHOD exit /b 2
echo The simulator will set the start pose and yaw after confirmation.
call "%~dp0run_experiment.bat" cityenviron_ego
exit /b %ERRORLEVEL%
