@echo off
setlocal
cd /d "%~dp0"
if exist ".venv-win\Scripts\python.exe" goto install
for %%V in (3.12 3.13) do (
    py -%%V -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        set "PROJECT_PYTHON=py -%%V"
        goto create
    )
)
python -c "import sys; sys.exit(sys.version_info[:2] not in ((3, 12), (3, 13)))" >nul 2>&1
if not errorlevel 1 (
    set "PROJECT_PYTHON=python"
    goto create
)
echo Install Python 3.12 or 3.13 for Windows, then run this file again.
echo https://www.python.org/downloads/windows/
pause
exit /b 1
:create
%PROJECT_PYTHON% -m venv .venv-win
if errorlevel 1 goto failed
:install
".venv-win\Scripts\python.exe" --version
".venv-win\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-windows-lock.txt
if errorlevel 1 goto failed
echo.
echo Setup complete. Double-click start_windows.cmd to start the application.
echo The first chat request downloads about 1.3 GB of model weights. Internet access is required.
pause
exit /b 0
:failed
echo.
echo Setup failed. Check the error above and your network connection, then retry.
pause
exit /b 1
