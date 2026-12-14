@echo off
rem ozet.json'dan rapor.html uretir ve Edge ile projedeki PDF'e basar.
setlocal
cd /d "%~dp0"
python -B rapor_uret.py || goto :hata
set "EDGE=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
if not exist "%EDGE%" set "EDGE=%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
"%EDGE%" --headless=new --disable-gpu --no-pdf-header-footer --user-data-dir="%TEMP%\rapor_edge" ^
  --print-to-pdf="%~dp0..\260201174_Edge_Detection\Kenar_Algilama_Rapor.pdf" "%~dp0rapor.html"
exit /b 0
:hata
echo Rapor uretilemedi.
pause
