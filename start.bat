@echo off
rem Double-click to start the dashboard in its own window (Windows).
rem Stop it by closing the minimised "Horserace server" window.
cd /d "%~dp0"
start "Horserace server" /min cmd /c python app.py
set tries=0
:wait
curl -s -o nul http://127.0.0.1:8050 && goto open
set /a tries+=1
if %tries% geq 30 (echo Server did not start. Run "python app.py" to see the error. & pause & exit /b 1)
timeout /t 1 /nobreak >nul
goto wait
:open
start "" msedge --app=http://127.0.0.1:8050
