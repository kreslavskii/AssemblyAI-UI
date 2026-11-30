@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "ASSEMBLYAI_PROMPTS_PATH=%~dp0config\prompts.yaml"
set "OPENAI_CONFIG_PATH=%~dp0config\openai_config.yaml"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PATH=%~dp0tools\ffmpeg\bin;%PATH%"
"%~dp0AssemblyAI.exe" %*
set "launchExitCode=%errorlevel%"
if not "%launchExitCode%"=="0" pause
exit /b %launchExitCode%
