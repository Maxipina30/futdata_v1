@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" start_dashboard.py
) else (
    python start_dashboard.py
)
