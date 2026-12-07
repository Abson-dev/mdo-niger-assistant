@echo off
REM MDO Niger assistant: opens the chat in your browser. It answers only with ANTHROPIC_API_KEY set.
REM Everyone signs in with an account. The first time, this file asks you to create yours (administrator);
REM add the others with: python manage_users.py add someone@example.org --name "First Last"
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title MDO Niger assistant
set "PY=%LOCALAPPDATA%\miniforge3\envs\mdo-agent\python.exe"
if not exist "%PY%" (
    echo The conda environment mdo-agent was not found. Create it: conda env create -f environment.yml
    pause
    exit /b 1
)
if not exist "data\annual.csv" (
    echo Building the assistant's tables from the MDO - Niger project...
    "%PY%" build_agent_data.py
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
"%PY%" manage_users.py first-admin
if errorlevel 1 (
    echo The first account could not be created.
    pause
    exit /b 1
)
start "" "http://127.0.0.1:8020"
"%PY%" web\app.py
pause
