@echo off
cd /d "%~dp0"
if exist venv\Scripts\activate.bat (
  call venv\Scripts\activate.bat
) else if exist ..\field_project\venv\Scripts\activate.bat (
  call ..\field_project\venv\Scripts\activate.bat
)
python -c "import flask, reportlab, openpyxl, tifffile, matplotlib" 2>nul || (
  echo Installing libraries for reports: reportlab, openpyxl...
  pip install flask reportlab openpyxl tifffile matplotlib
)
python -c "import torch, torchvision" 2>nul || (
  echo PyTorch not found, installing torch torchvision - this can take several minutes...
  pip install torch torchvision
)
python -m src.web.app
pause
