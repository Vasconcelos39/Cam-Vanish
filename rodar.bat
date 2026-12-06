@echo off
cd /d "%~dp0"
if not exist .venv (
    echo Criando ambiente Python...
    py -3.13 -m venv .venv || goto :erro
)
rem confere as dependencias toda vez (rapido quando ja esta tudo instalado)
.venv\Scripts\python -m pip install -q --disable-pip-version-check -r requirements.txt || goto :erro
.venv\Scripts\python -m camvanish %*
exit /b %errorlevel%
:erro
echo Falhou. Precisa do Python 3.13 instalado (python.org).
pause
exit /b 1
