@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-win\Scripts\python.exe" (
    echo Run setup_windows.cmd once before starting the application.
    pause
    exit /b 1
)
echo Open http://127.0.0.1:18780 in your browser once the server starts.
echo Keep this window open while using the app. Press Ctrl+C to stop.
".venv-win\Scripts\python.exe" -B -m streamlit run app.py --server.address 127.0.0.1 --server.port 18780
if errorlevel 1 pause
