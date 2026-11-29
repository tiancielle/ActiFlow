@echo off
rem ActiFlow Live : double-clic pour lancer la démo temps réel (webcam + navigateur)
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Environnement .venv introuvable : lance d'abord setup_env.ps1
    pause
    exit /b 1
)
".venv\Scripts\python.exe" app\actiflow_live.py %*
if errorlevel 1 pause
