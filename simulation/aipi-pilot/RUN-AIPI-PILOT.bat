@echo off
title AI PI pilot (Hook Lab) - leave this window open
set PYTHONUTF8=1
cd /d "%~dp0"
echo AI PI pilot: 6 replies x 5 seeds on a 50 person simulated X crowd.
echo First time it also builds the crowd (15 to 30 minutes). Total about 3 to 6 hours.
echo Estimated spend is capped at 20 dollars. Results land in aipi-pilot\out\
echo.
powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing http://localhost:5001 -TimeoutSec 5 | Out-Null; exit 0 } catch { if ($_.Exception.Response) { exit 0 } else { exit 1 } }"
if errorlevel 1 (
  echo Starting the Hook Lab backend in its own window...
  start "Hook Lab backend" cmd /c "%~dp02-START-MIROFISH.bat"
  timeout /t 45 /nobreak >nul
)
uv run --python 3.12 --with requests --with pyyaml python aipi-pilot\aipi_pilot.py --mirofish-dir "%~dp0MiroFish" all
if exist "aipi-pilot\out\pilot_report.md" notepad "aipi-pilot\out\pilot_report.md"
pause
