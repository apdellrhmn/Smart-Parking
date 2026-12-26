@echo off
cd /d "%~dp0"
python classic_app.py
if errorlevel 1 pause
