@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"
start "" cmd /c "timeout /t 15 /nobreak >nul && start http://127.0.0.1:8001"
uvicorn app.main:app --host 127.0.0.1 --port 8001
pause
