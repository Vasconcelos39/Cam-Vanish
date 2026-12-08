@echo off
rem Gera dist\CamVanish\CamVanish.exe (pasta com tudo dentro) e dist\CamVanish-windows.zip pra baixar no outro PC.
cd /d "%~dp0"
if not exist .venv (
    py -3.13 -m venv .venv || goto :erro
)
.venv\Scripts\python -m pip install -q --disable-pip-version-check -r requirements.txt pyinstaller || goto :erro
rem modelos de IA vao embutidos no .exe (nao precisa baixar nada no outro PC)
.venv\Scripts\python -c "from camvanish.vision import ensure_models; from camvanish.paths import models_dir; ensure_models(models_dir())" || goto :erro
.venv\Scripts\pyinstaller --noconfirm --clean --name CamVanish --console --collect-all mediapipe --add-data "models;models" --exclude-module pytest CamVanish.py || goto :erro
powershell -NoProfile -Command "Compress-Archive -Force dist\CamVanish dist\CamVanish-windows.zip" || goto :erro
echo.
echo Pronto: dist\CamVanish-windows.zip
exit /b 0
:erro
echo Falhou o build.
exit /b 1
