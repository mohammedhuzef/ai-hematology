@echo off
echo ========================================================
echo   Starting AI Hematology Analyzer (Backend + Frontend)
echo ========================================================

echo Starting FastAPI Backend on port 8001...
start "AI Hematology - Backend (8001)" cmd /k "call .\venv\Scripts\activate.bat && python -m uvicorn backend.main:app --host 0.0.0.0 --port 8001"

timeout /t 3 /nobreak >nul

echo Starting Streamlit Frontend on port 8501...
start "AI Hematology - Frontend (8501)" cmd /k "call .\venv\Scripts\activate.bat && streamlit run frontend/app.py --server.port 8501"

echo.
echo Both services launched in separate windows!
echo Backend:  http://localhost:8001
echo Frontend: http://localhost:8501
pause
