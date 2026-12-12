@echo off
cd /d "%~dp0"
if not exist .venv (
    py -m venv .venv || python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements-dashboard.txt || (rmdir /s /q .venv & pause & exit /b 1)
)
.venv\Scripts\python -m streamlit run app.py
pause
