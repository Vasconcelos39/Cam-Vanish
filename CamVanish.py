"""Ponto de entrada do .exe (o PyInstaller precisa de um script, não de um pacote).

O .exe roda sem janela de console: o que seria impresso vai pra %LOCALAPPDATA%/CamVanish/log.txt,
e um erro inesperado aparece numa janela do Windows.
"""
import os
import sys
import traceback
from pathlib import Path

if sys.stdout is None or sys.stderr is None:
    folder = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "CamVanish"
    folder.mkdir(parents=True, exist_ok=True)
    sys.stdout = sys.stderr = open(folder / "log.txt", "w", encoding="utf-8", buffering=1)

from camvanish.app import _alert, main  # noqa: E402

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        _alert("O Cam Vanish fechou por um erro inesperado. Detalhes em %LOCALAPPDATA%\\CamVanish\\log.txt")
        sys.exit(1)
