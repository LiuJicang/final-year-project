@echo off
REM InST Gradio 桌面模式启动脚本

echo ======================================================================
echo InST Gradio - Desktop Mode
echo ======================================================================
echo.

echo [1/2] Activating conda environment: ldm
call conda activate ldm
if errorlevel 1 (
    echo [Error] Failed to activate conda environment "ldm".
    echo Please ensure Anaconda is installed and environment exists.
    pause
    exit /b 1
)

echo [2/2] Launching app in desktop mode...
python app_gradio.py --mode desktop %*

echo.
echo Process finished. Press any key to exit...
pause > nul
