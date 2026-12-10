@echo off
title NETRIX Station Video Analytics
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch_station.ps1"
if errorlevel 1 (
    echo.
    echo [ERROR] NETRIX exited with an error. Check logs\station_launch.log for details.
    pause
)
