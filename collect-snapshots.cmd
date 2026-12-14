@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "snapshot_python=python"
if exist "..\.venv312\Scripts\python.exe" set "snapshot_python=..\.venv312\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "snapshot_python=.venv\Scripts\python.exe"
if exist ".venv312\Scripts\python.exe" set "snapshot_python=.venv312\Scripts\python.exe"
"%snapshot_python%" -m src.database collect-snapshots %*
set "snapshot_result=%errorlevel%"
popd
exit /b %snapshot_result%
