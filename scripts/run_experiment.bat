@echo off
setlocal
set "PROJECT_ROOT=%~dp0..\"
set "PYTHON=%PROJECT_ROOT%.venv-win\Scripts\python.exe"
set "PYTHONPATH=%PROJECT_ROOT%"
echo %UAV_TASK_VERSION%  %group%  /  EGO-Planner Ubuntu-20.04
"%PYTHON%" -m icv_nav.cli interactive --config "%PROJECT_ROOT%configs\%~1.yaml" --max-steps 10
set "NAV_EXIT=%ERRORLEVEL%"
echo The session ended. This window will close in 10 seconds.
powershell.exe -NoProfile -Command "Start-Sleep -Seconds 10"
exit /b %NAV_EXIT%
