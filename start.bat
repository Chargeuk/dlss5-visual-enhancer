@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title DLSS 5 Visual Enhancer
cls
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONIOENCODING=utf-8"
set "GRADIO_ANALYTICS_ENABLED=False"
if not defined GRADIO_SERVER_NAME set "GRADIO_SERVER_NAME=0.0.0.0"
if not defined GRADIO_SERVER_PORT set "GRADIO_SERVER_PORT=7865"
set "GRADIO_TEMP_DIR=%~dp0temp\gradio"
if not exist "%GRADIO_TEMP_DIR%" mkdir "%GRADIO_TEMP_DIR%"
if not exist "%~dp0logs" mkdir "%~dp0logs"
rem Restart after every Python exit so even a clean exit keeps the service available.
:restart
"%~dp0bin\python-3.13.15-embed-amd64\python.exe" "%~dp0app.py"
set "PYTHON_EXIT_CODE=%errorlevel%"
>>"%~dp0logs\launcher.log" echo [%date% %time%] Python exited with code %PYTHON_EXIT_CODE%
timeout /t 5 /nobreak
goto restart
