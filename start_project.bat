@echo off
TITLE EmoSense AI - Startup Launcher
COLOR 0D

echo =====================================================================
echo          EmoSense AI - Personalized Well-Being System
echo =====================================================================
echo.

:: Detect root directory
set "ROOT_DIR=%~dp0"
cd /d "%ROOT_DIR%"

:: Check Python installation
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python was not found in PATH!
    echo Please install Python 3.10+ and check 'Add Python to PATH'.
    pause
    exit /b 1
)

:: Check Node.js installation
where node >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Node.js was not found in PATH!
    echo Please install Node.js 18+ from https://nodejs.org/
    pause
    exit /b 1
)

:: Step 1: Check Backend Virtual Environment
echo [1/3] Preparing Python Virtual Environment...
if not exist ".venv\Scripts\activate.bat" (
    echo Creating virtual environment in .venv...
    python -m venv .venv
    echo Installing backend dependencies...
    call .venv\Scripts\pip.exe install -r backend\requirements.txt
)

:: Step 2: Check Frontend Dependencies
echo [2/3] Checking Frontend Dependencies...
if not exist "frontend\node_modules\" (
    echo Installing frontend packages...
    cd /d "%ROOT_DIR%frontend"
    call npm install --legacy-peer-deps
    cd /d "%ROOT_DIR%"
)

:: Step 3: Launch Servers
echo [3/3] Starting EmoSense AI Services...
echo.
echo Launching Backend Server on http://localhost:8000 ...
start "EmoSense AI - Backend (FastAPI)" cmd /k "cd /d ""%ROOT_DIR%backend"" && call ..\.venv\Scripts\activate.bat && uvicorn main:app --reload --port 8000"

echo Launching Frontend Server on http://localhost:5173 ...
start "EmoSense AI - Frontend (React + Vite)" cmd /k "cd /d ""%ROOT_DIR%frontend"" && npm run dev"

echo.
echo =====================================================================
echo  Services started successfully!
echo.
echo  * Frontend: http://localhost:5173
echo  * Backend API: http://localhost:8000
echo  * Interactive API Docs: http://localhost:8000/docs
echo.
echo  Keep the terminal windows open while using EmoSense AI.
echo =====================================================================
echo.
pause
