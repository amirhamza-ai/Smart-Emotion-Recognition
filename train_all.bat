@echo off
call .venv\Scripts\activate
python -m src.train_cnn --epochs 45 --batch-size 128
if errorlevel 1 pause & exit /b 1
python -m src.train_classical
if errorlevel 1 pause & exit /b 1
python -m src.evaluate
pause
