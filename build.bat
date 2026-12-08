@echo off
rem Gera dist\CamVanish-Setup.exe (instalador) e dist\CamVanish-windows.zip (versao sem instalar).
cd /d "%~dp0"
if not exist .venv (
    py -3.13 -m venv .venv || goto :erro
)
.venv\Scripts\python -m pip install -q --disable-pip-version-check -r requirements.txt pyinstaller || goto :erro
rem modelos de IA vao embutidos no .exe (nao precisa baixar nada no outro PC)
.venv\Scripts\python -c "from camvanish.vision import ensure_models; from camvanish.paths import models_dir; ensure_models(models_dir())" || goto :erro
if not exist build mkdir build
.venv\Scripts\python -c "from camvanish.tray import _icon_image; _icon_image(256).save('build/camvanish.ico', sizes=[(16,16),(32,32),(48,48),(64,64),(128,128),(256,256)])" || goto :erro
rem --windowed: sem janela preta de console
.venv\Scripts\pyinstaller --noconfirm --name CamVanish --windowed --icon build\camvanish.ico --collect-all mediapipe --add-data "models;models" --exclude-module pytest CamVanish.py || goto :erro
powershell -NoProfile -Command "Compress-Archive -Force dist\CamVanish dist\CamVanish-windows.zip" || goto :erro
for /f %%v in ('.venv\Scripts\python -c "import camvanish; print(camvanish.__version__)"') do set VERSAO=%%v
set ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe
if not exist "%ISCC%" set ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe
if exist "%ISCC%" (
    "%ISCC%" /Q /DAppVersion=%VERSAO% installer.iss || goto :erro
    echo Pronto: dist\CamVanish-Setup.exe
) else (
    echo Inno Setup 6 nao encontrado: so o zip foi gerado.
)
echo Pronto: dist\CamVanish-windows.zip
exit /b 0
:erro
echo Falhou o build.
exit /b 1
