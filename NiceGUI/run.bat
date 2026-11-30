@echo off
rem Compatibility launcher; the root project now runs NiceGUI.
call "%~dp0..\run.bat" %*
exit /b %errorlevel%
