@echo off
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 -m pip install -r requirements.txt
  py -3 play.py
) else (
  python -m pip install -r requirements.txt
  python play.py
)
pause
