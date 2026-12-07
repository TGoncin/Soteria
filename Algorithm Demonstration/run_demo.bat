@echo off
rem Double-click to start the security-fix commit demo.
rem First run: creates a Python environment outside OneDrive (short path, not synced) and installs
rem the packages, which takes a few minutes. Later runs start in a few seconds.
rem TensorFlow needs Python 3.13 or 3.14 (it has no package for 3.15 yet), so this picks one of those.
setlocal
cd /d "%~dp0"
set "VENV=%LOCALAPPDATA%\ense412_demo_venv"
set "PY=%VENV%\Scripts\python.exe"

rem ---- find Python 3.14 (or 3.13)
set "BASE="
py -3.14 -c "pass" >nul 2>nul && set "BASE=py -3.14"
if not defined BASE if exist "C:\Python314\python.exe" set "BASE=C:\Python314\python.exe"
if not defined BASE py -3.13 -c "pass" >nul 2>nul && set "BASE=py -3.13"
if not defined BASE (
    echo Python 3.14 or 3.13 is needed - TensorFlow does not support newer versions yet.
    echo Install Python 3.14 from python.org and run this again.
    goto :fail
)

rem ---- create the environment, or rebuild it if it was made with an unsupported Python
if not exist "%PY%" goto :create
"%PY%" -c "import sys; sys.exit(0 if sys.version_info[:2] in [(3, 13), (3, 14)] else 1)"
if not errorlevel 1 goto :install
echo The existing environment uses an unsupported Python version - rebuilding it ...
:create
echo Creating a Python environment in %VENV% with %BASE% ...
%BASE% -m venv --clear "%VENV%" || goto :fail

:install
"%PY%" -c "import streamlit, tensorflow, sklearn" >nul 2>nul
if not errorlevel 1 goto :models
echo Installing packages - the first time this takes a few minutes ...
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt || goto :fail

:models
if exist "demo_models\meta.json" goto :run
echo No trained models found - training them now, about 10 minutes ...
"%PY%" train_demo_models.py || goto :fail

:run
echo.
echo Opening the demo at http://localhost:8501  (close this window to stop it)
start "" http://localhost:8501
"%PY%" -m streamlit run demo_app.py --server.headless true --browser.gatherUsageStats false
goto :eof

:fail
echo.
echo Something went wrong - see the messages above.
pause
