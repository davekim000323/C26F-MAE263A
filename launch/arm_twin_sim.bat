@echo off
rem Digital twin, simulation only. No motors are touched.
rem Others on the same Wi-Fi can open the link printed below.
cd /d "%~dp0..\digital_twin"
if exist "..\.venv\Scripts\python.exe" ("..\.venv\Scripts\python.exe" twin_server.py --port 8264 --lan) else (python twin_server.py --port 8264 --lan)
pause
