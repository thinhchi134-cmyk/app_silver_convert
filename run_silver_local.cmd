@echo off
setlocal
set "SILVER_PYTHON=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%SILVER_PYTHON%" (
    echo Python 3.12 was not found at "%SILVER_PYTHON%".
    echo See README.md for setup.
    exit /b 1
)
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE="
"%SILVER_PYTHON%" "%~dp0main.py"
exit /b %errorlevel%
