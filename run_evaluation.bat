@echo off
REM 风格迁移评估工具 - Windows 批处理脚本

REM 使用 UTF-8 代码页，避免中文乱码
chcp 65001 > nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

echo ======================================================================
echo 🎨 InST 风格迁移效果评估工具
echo ======================================================================
echo.

REM 激活 conda 环境
echo 🔧 激活 ldm 环境...
call conda activate ldm
if errorlevel 1 (
    echo ❌ 错误: 无法激活 ldm 环境
    echo 请确保已安装 Anaconda 并创建了 ldm 环境
    pause
    exit /b 1
)

echo ✅ 环境已激活
echo.

REM 运行评估
echo 🚀 开始评估...
python scripts/run_evaluation.py

REM 暂停以查看结果
echo.
echo 按任意键退出...
pause > nul
