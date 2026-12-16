@echo off
cd /d "%~dp0"
set "VENV="
for %%D in ("venv" ".venv" "..\venv" "..\field_project\venv" "..\..\field_project\venv" "..\..\venv" "..\..\..\field_project\venv") do (
  if not defined VENV if exist "%%~D\Scripts\activate.bat" set "VENV=%%~D"
)
if not defined VENV (
  echo Python environment ^(venv^) not found next to the project.
  echo Looked in: venv, ..\field_project\venv, ..\..\field_project\venv
  echo Find the folder that contains Scripts\activate.bat and move the project next to it,
  echo or run: pip install -r requirements.txt
  pause
  exit /b 1
)
echo Using environment: %VENV%
call "%VENV%\Scripts\activate.bat"
python -m src.web.app
pause
