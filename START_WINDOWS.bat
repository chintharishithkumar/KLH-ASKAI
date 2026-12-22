@echo off
setlocal
cd /d "%~dp0"
echo KLH AskAI - GENesis AI 1.0
echo.
where py >nul 2>&1 || (echo Install Python 3.11 or 3.12 from python.org first. & goto fail)
where ollama >nul 2>&1 || (echo Install Ollama from https://ollama.com/download first. & goto fail)
ollama list >nul 2>&1 || (echo Start the Ollama application and run this script again. & goto fail)
echo This setup installs Python packages and downloads the pretrained models if needed.
choice /m "Continue"
if errorlevel 2 exit /b 0
ollama pull qwen2.5:3b || goto fail
ollama pull nomic-embed-text || goto fail
if not exist ".venv\Scripts\python.exe" py -3 -m venv .venv
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
".venv\Scripts\python.exe" warmup.py || goto fail
echo.
echo Open http://127.0.0.1:8000 in your browser after the server starts.
echo Press Ctrl+C to stop the portal.
".venv\Scripts\python.exe" app.py
goto end
:fail
echo Setup stopped. Read the error above and check README.md.
pause
exit /b 1
:end
pause
