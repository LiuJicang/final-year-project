@echo off
REM InST Gradio 网页模式启动脚本

echo ======================================================================
echo InST Gradio - Web Mode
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

echo [2/2] Launching app in web mode...
echo [Info] Browser URL for this machine: http://127.0.0.1:7860
echo [Info] For other devices, use this machine's LAN IP shown in terminal logs.
echo [Info] Do not open http://0.0.0.0:7860 directly in browser.
python app_gradio.py --mode web %*

echo.
echo Process finished. Press any key to exit...
pause > nul
