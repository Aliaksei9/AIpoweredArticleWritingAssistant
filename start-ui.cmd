@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "ui_python=python"
if exist "..\.venv312\Scripts\python.exe" set "ui_python=..\.venv312\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "ui_python=.venv\Scripts\python.exe"
if exist ".venv312\Scripts\python.exe" set "ui_python=.venv312\Scripts\python.exe"
if not defined HF_HOME if exist "..\.cache\huggingface" set "HF_HOME=%~dp0..\.cache\huggingface"
"%ui_python%" -m src.ui %*
set "ui_result=%errorlevel%"
popd
exit /b %ui_result%
