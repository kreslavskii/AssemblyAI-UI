@echo off
setlocal
if defined ASSEMBLYAI_SKIP_NAME_REPAIR goto :launch
cd /d "%~dp0"
rem Published sources do not include the private research recovery manifest.
if not exist "repair_repository.py" if not exist "repair_repository (*).py" goto :run_app
set "RUNNER=%TEMP%\assemblyai-run.bat"
copy /y "%~f0" "%RUNNER%" >nul
if errorlevel 1 (
  echo Не удалось подготовить запуск.
  pause
  exit /b 1
)
set "ASSEMBLYAI_ROOT=%~dp0"
set "ASSEMBLYAI_SKIP_NAME_REPAIR=1"
"%RUNNER%" %*

:launch
cd /d "%ASSEMBLYAI_ROOT%"
call :repair_names
set "repairExitCode=%errorlevel%"
if "%repairExitCode%"=="0" goto :run_app
echo Восстановление имён завершилось с кодом %repairExitCode%.
echo Отчёт: build\name-recovery
pause
if not "%repairExitCode%"=="2" exit /b %repairExitCode%

:run_app
uv run --locked python -m src %*
set "launchExitCode=%errorlevel%"
if not "%launchExitCode%"=="0" pause
exit /b %launchExitCode%

:repair_names
set "REPAIR="
if exist "repair_repository.py" (
  set "REPAIR=repair_repository.py"
  goto :run_repair
)
set "COPY_COUNT=0"
for %%F in ("repair_repository (*).py") do (
  set "REPAIR=%%~nxF"
  set /a COPY_COUNT+=1
)
if "%COPY_COUNT%"=="1" goto :run_repair
echo Нужна одна копия repair_repository.py. Найдено: %COPY_COUNT%.
exit /b 1

:run_repair
uv run --no-project --python 3.12 python "%REPAIR%" --repair
exit /b %errorlevel%
