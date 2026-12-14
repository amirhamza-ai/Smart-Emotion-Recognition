@echo off
echo Creating Python 3.11 virtual environment...
py -3.11 -m venv .venv
if errorlevel 1 (
  echo Python 3.11 was not found. Install Python 3.11 or edit this script to use your installed compatible version.
  pause
  exit /b 1
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python check_environment.py
pause
