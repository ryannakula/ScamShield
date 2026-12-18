@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3.12 -m venv .venv || goto failed
)
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto failed
.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost || goto failed
exit /b 0
:failed
echo Check that Python 3.12 and the Windows Python launcher are installed and your connection is available.
pause
exit /b 1
