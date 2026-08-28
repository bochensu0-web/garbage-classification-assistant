@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [FAIL] Project virtual environment .venv was not found.
    echo        Create it with Python 3.12: py -3.12 -m venv .venv
    pause
    exit /b 1
)

set "PYTHON=.venv\Scripts\python.exe"
%PYTHON% -c "import torch, torchvision; from PIL import Image; print('[OK] torch=' + torch.__version__ + ', torchvision=' + torchvision.__version__)"
if %errorlevel% neq 0 (
    echo [FAIL] Vision dependencies are missing. Install the project requirements first.
    pause
    exit /b 1
)

%PYTHON% -c "from vision.health import get_vision_health; r=get_vision_health(); print(r); raise SystemExit(0 if r.get('ready') and r.get('mode') == 'vision' else 1)"
if %errorlevel% neq 0 (
    echo [FAIL] CNN model loading or inference failed; refusing to start with demo results.
    pause
    exit /b 1
)

echo [START] Open http://127.0.0.1:4175/ in your browser.
%PYTHON% final_server.py --port 4175
pause
