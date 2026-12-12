@echo off
setlocal
cd /d "%~dp0"
title Vedic Ayurveda AI - local

rem ---- find Python
set PY=python
where python >nul 2>nul || set PY=py -3
%PY% --version >nul 2>nul || (echo Python 3.10+ is required. Install it from python.org and run again.& pause & exit /b 1)

rem ---- virtual environment + dependencies (first run only installs)
if not exist .venv\Scripts\python.exe (
  echo Creating virtual environment...
  %PY% -m venv .venv || (echo Could not create .venv& pause & exit /b 1)
)
call .venv\Scripts\activate.bat
echo Installing / checking dependencies...
python -m pip install --quiet --disable-pip-version-check -r requirements.txt || (echo pip install failed& pause & exit /b 1)

rem ---- never commit secrets: make sure .env.local is git-ignored
if exist .git (
  findstr /x /c:".env.local" .gitignore >nul 2>nul || (echo.>>.gitignore & echo .env.local>>.gitignore & echo Added .env.local to .gitignore)
)

if not exist .env.local (
  copy .env.example .env.local >nul
  echo Created .env.local - open it, fill in the values, then run this file again.
  notepad .env.local
  pause & exit /b 1
)
if not exist data\index\corpus_records.jsonl echo [warn] data\index is missing - chat will report "Search index files are missing".

echo.
echo Frontend + backend starting on http://localhost:3000
start "" /b cmd /c "timeout /t 3 >nul & start http://localhost:3000"
python dev_server.py
pause
