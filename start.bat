@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Find Python: try "python" first, then the "py" launcher
set PY=
python --version >nul 2>&1 && set PY=python
if not defined PY py --version >nul 2>&1 && set PY=py
if not defined PY (
  echo [ERROR] Python not found. Install Python 3.10+ and tick "Add to PATH".
  pause
  exit /b 1
)
rem Notepad sometimes saves .env as .env.txt
if not exist .env if exist .env.txt ren .env.txt .env
%PY% dictate.py
echo.
echo Program exited. If there is an error above, take a screenshot.
pause
