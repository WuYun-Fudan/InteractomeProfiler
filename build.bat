@echo off
setlocal enabledelayedexpansion

rem --- Robust Path Setup ---
rem This ensures the path has no trailing backslash, which can interfere with quotes.
set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"

set "SRC_DIR=%PROJECT_ROOT%\src"
set "VENV_NAME=InteractomeProfiler_env"

echo.
echo ===================================================
echo == InteractomeProfiler Build Script (Conda Version)
echo ===================================================
echo Project Root: "%PROJECT_ROOT%"
echo Source Dir:   "%SRC_DIR%"
echo.

echo Step 1: Creating a clean Conda environment '%VENV_NAME%'...
call conda env remove --name %VENV_NAME% --yes > nul 2>&1
echo Creating new environment...
call conda create --name %VENV_NAME% python=3.11 --yes
if %errorlevel% neq 0 (
    echo Failed to create Conda environment. Please ensure Conda is installed and initialized.
    pause
    exit /b 1
)

echo Activating Conda environment...
call conda activate %VENV_NAME%
if "%CONDA_DEFAULT_ENV%" neq "%VENV_NAME%" (
    echo Failed to activate Conda environment.
    pause
    exit /b 1
)

echo.
echo Step 2: Installing required dependencies via pip...
python -m pip install --upgrade pip
pip install PySimpleGUI-4.60.5-py3-none-any.whl pandas==1.5.3 numpy==1.24.3 scipy==1.11.4 matplotlib==3.7.5 matplotlib-venn==0.11.10 statsmodels==0.14.1 adjustText==0.8 scikit-learn==1.3.2 requests==2.31.0 pyinstaller==5.13.2 tabulate
if %errorlevel% neq 0 (
    echo Failed to install dependencies.
    pause
    exit /b 1
)

echo.

echo.
echo Step 2.5: Fixing setuptools for PyInstaller 5.x ...
pip install "setuptools==65.5.0" --force-reinstall

echo Step 3: Checking for UPX...
set "UPX_DIR=%PROJECT_ROOT%\upx"
if not exist "%UPX_DIR%\upx.exe" (
    echo.
    echo ================================== ERROR ===================================
    echo UPX not found at: "%UPX_DIR%\upx.exe"
    echo Please manually download UPX from https://github.com/upx/upx/releases
    echo and place upx.exe into the 'upx' folder in your project directory.
    echo ============================================================================
    echo.
    pause
    exit /b 1
)
echo UPX found locally. Skipping download.

echo.
echo Step 4: Packaging the application with PyInstaller...

rem Define the script to be packaged
set "SCRIPT_TO_PACKAGE=%SRC_DIR%\main.py"

echo Packaging script: "%SCRIPT_TO_PACKAGE%"

rem Added various hidden imports to handle complex dependencies from scientific libraries.
pyinstaller --noconfirm --onefile --windowed --name "InteractomeProfiler" --icon "%SRC_DIR%\assets\icon.ico" --add-data "%SRC_DIR%\assets;assets" --hidden-import "scipy._lib.messagestream" --hidden-import "sklearn.utils._typedefs" --hidden-import "sklearn.neighbors._typedefs" --hidden-import "sklearn.utils._heap" --hidden-import "sklearn.utils._sorting" --hidden-import "tabulate" --upx-dir "%UPX_DIR%" --distpath "%PROJECT_ROOT%\dist" --workpath "%PROJECT_ROOT%\build" --specpath "%PROJECT_ROOT%" --clean "%SCRIPT_TO_PACKAGE%"

if %errorlevel% neq 0 (
    echo.
    echo ===================================
    echo == PACKAGING FAILED.
    echo ===================================
    echo.
    pause
    exit /b 1
)

echo.
echo Step 5: Cleaning up build artifacts...
call conda deactivate
call conda env remove --name %VENV_NAME% --yes

rmdir /s /q "%PROJECT_ROOT%\build"
del "%PROJECT_ROOT%\InteractomeProfiler.spec"

echo.
echo ===================================================
echo == Build Successful!
echo ===================================================
if exist "%PROJECT_ROOT%\dist\InteractomeProfiler.exe" (
    echo Executable created at: "%PROJECT_ROOT%\dist\InteractomeProfiler.exe"
    for %%F in ("%PROJECT_ROOT%\dist\InteractomeProfiler.exe") do (
        set /a size_kb=%%~zF/1024
        echo Size: !size_kb! KB
    )
) else (
    echo Error: Executable not found where expected.
)
echo.

pause
endlocal
