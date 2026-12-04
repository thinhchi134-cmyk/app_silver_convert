@echo off
setlocal
set "SILVER_PYTHON=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%SILVER_PYTHON%" (
    echo Python 3.12 was not found. See README.md.
    exit /b 1
)
if "%~1"=="" (
    echo Usage: run_silver_smb.cmd DOMAIN\username
    echo Windows will prompt for the network password.
    exit /b 2
)
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE="
runas.exe /netonly /user:"%~1" "\"%SILVER_PYTHON%\" \"%~dp0main.py\""
exit /b %errorlevel%
