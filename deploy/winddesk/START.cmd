@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=py -3"
where py >nul 2>&1 || set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
%PY% -X utf8 -c "import sys; sys.exit(sys.version_info < (3,10))" || goto failed
%PY% -X utf8 check.py || goto failed
%PY% -X utf8 demo.py || goto failed
echo PASS - offline demo only. No live data downloaded.
popd
pause
exit /b 0
:failed
echo FAIL - check Python 3.10+ and the extracted files.
popd
pause
exit /b 2
