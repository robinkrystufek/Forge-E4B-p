@echo off
setlocal
title Trial 3 Clean-room Validation
if not exist "%~dp0cleanroom.py" (
    echo ERROR: Keep this BAT beside cleanroom.py in the trial3 directory.
    set "RC=2"
    goto finish
)
where py >nul 2>nul
if errorlevel 1 (
    echo ERROR: Python launcher with Python 3.11 is required.
    set "RC=1"
    goto finish
)
py -3.11 -u "%~dp0cleanroom.py" %*
set "RC=%ERRORLEVEL%"
:finish
echo.
echo Validation finished with exit code %RC%.
echo See the workspace validation.log and cleanroom-receipt.json if created.
pause
exit /b %RC%
