@echo off
rem Double-click to open the dashboard as an app window (Windows). Close the window to stop it.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Project environment not found. Create .venv and install requirements first.
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" launcher.pyw
