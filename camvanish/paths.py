"""Onde ficam os modelos de IA e a pasta debug/, rodando pelo código ou pelo .exe empacotado."""
import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)  # True dentro do CamVanish.exe (PyInstaller)


def app_dir():
    """Pasta do app: a do .exe, ou a raiz do repositório."""
    return Path(sys.executable).parent if FROZEN else Path(__file__).resolve().parent.parent


def models_dir():
    """No .exe os modelos vêm embutidos; rodando pelo código ficam em models/ (baixados na 1ª vez)."""
    return Path(getattr(sys, "_MEIPASS", app_dir())) / "models" if FROZEN else app_dir() / "models"
