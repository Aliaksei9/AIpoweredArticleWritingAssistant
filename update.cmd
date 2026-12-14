@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "update_python=python"
if exist "..\.venv312\Scripts\python.exe" set "update_python=..\.venv312\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "update_python=.venv\Scripts\python.exe"
if exist ".venv312\Scripts\python.exe" set "update_python=.venv312\Scripts\python.exe"
"%update_python%" -m src.database update %*
set "update_result=%errorlevel%"
popd
exit /b %update_result%
