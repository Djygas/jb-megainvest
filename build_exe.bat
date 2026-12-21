@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo ============================================================
echo   Сборка JB MegaInvest v5.0 MEGA (Windows EXE + установщик)
echo ============================================================
echo.
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Создание виртуального окружения...
    python -m venv .venv
    if errorlevel 1 goto :fail
)
echo [2/3] Установка зависимостей...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt --quiet
if errorlevel 1 goto :fail
echo [3/3] Сборка onedir + portable EXE + установщик Inno Setup...
".venv\Scripts\python.exe" tools\build_exe.py
if errorlevel 1 goto :fail
echo.
echo ============================================================
echo   Готово!
echo   Portable:    dist\JBMegaInvest-portable-5.0.0.exe
echo   Установщик:  dist_installer\JBMegaInvest-Setup-5.0.0.exe
echo   Хэши:        dist\SHA256SUMS.txt
echo ============================================================
pause
exit /b 0
:fail
echo.
echo ОШИБКА сборки. Проверьте сообщения выше и логи в build_logs\.
pause
exit /b 1
