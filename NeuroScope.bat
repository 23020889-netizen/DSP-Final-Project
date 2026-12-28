@echo off
rem Windows: double-click this file.
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHON="
call :try py -3.13
call :try py -3.14
call :try py -3.12
call :try python
if not defined PYTHON goto missing

%PYTHON% scripts\launch.py %*
set "CODE=%errorlevel%"
if not "%CODE%"=="0" pause
exit /b %CODE%

:try
if defined PYTHON exit /b
%* -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>nul
if not errorlevel 1 set "PYTHON=%*"
exit /b

:missing
echo Can Python 3.13: https://www.python.org/downloads/
pause
exit /b 1
