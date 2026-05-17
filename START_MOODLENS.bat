@echo off
title MoodLens - Starting...
color 0A

echo.
echo  ==========================================
echo    MoodLens - Emotion Analysis
echo  ==========================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo  ERROR: Python not found.
    echo  Install from https://python.org
    echo  Tick "Add Python to PATH" during install.
    pause & exit /b
)

echo  [1/3] Python found.
echo  [2/3] Installing Flask and numpy if needed...
pip install flask numpy scikit-learn scipy --quiet --disable-pip-version-check
echo  [3/3] Starting MoodLens...
echo.
echo  Browser will open automatically.
echo  Close this window to stop the app.
echo.

python app.py
pause