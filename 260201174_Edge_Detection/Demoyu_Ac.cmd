@echo off
setlocal
cd /d "%~dp0"
python -B app.py
if errorlevel 1 (
    echo.
    echo Demo acilamadi. Python kurulumunu kontrol edin.
    echo Gerekli paketler: python -m pip install -r requirements.txt
    pause
)
