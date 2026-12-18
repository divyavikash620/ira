@echo off
setlocal enabledelayedexpansion

echo ======================================================
echo  Installing Ira Voice Assistant to Windows Startup
echo ======================================================

set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR:~-1%"=="\" set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
set "VBS_PATH=%PROJECT_DIR%\start_ira_background.vbs"
set "STARTUP_FOLDER=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
set "SHORTCUT_PATH=%STARTUP_FOLDER%\IraVoiceAssistant.lnk"

if not exist "%VBS_PATH%" (
    echo [ERROR] Could not find: %VBS_PATH%
    exit /b 1
)

echo Target Launcher: %VBS_PATH%
echo Startup Shortcut: %SHORTCUT_PATH%

powershell -NoProfile -Command ^
    "$ws = New-Object -ComObject WScript.Shell; " ^
    "$s = $ws.CreateShortcut('%SHORTCUT_PATH%'); " ^
    "$s.TargetPath = 'wscript.exe'; " ^
    "$s.Arguments = '\"%VBS_PATH%\"'; " ^
    "$s.WorkingDirectory = '%PROJECT_DIR%'; " ^
    "$s.Description = 'Ira Voice Assistant Background Service'; " ^
    "$s.Save()"

if %ERRORLEVEL% EQU 0 (
    echo.
    echo [SUCCESS] Ira Voice Assistant successfully added to Windows Startup!
    echo Ira will now start silently in the background whenever you log into Windows.
) else (
    echo.
    echo [ERROR] Failed to register shortcut in Startup folder.
)

echo ======================================================
