"""Confere em segundo plano se saiu versão nova no GitHub. Só lê a página pública de releases: nada é enviado."""
import json
import threading
import urllib.request

from . import __version__

LATEST = "https://api.github.com/repos/Vasconcelos39/Cam-Vanish/releases/latest"
PAGE = "https://github.com/Vasconcelos39/Cam-Vanish/releases/latest"


def _parse(tag):
    try:
        return tuple(int(x) for x in tag.lstrip("v").split("."))
    except ValueError:
        return ()


def newer(tag, current=__version__):
    return _parse(tag) > _parse(current)


class UpdateCheck:
    """result vira a tag nova (ex.: 'v0.7.0') quando existir; fica None se não tiver ou sem internet."""

    def __init__(self):
        self.result = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            req = urllib.request.Request(LATEST, headers={"User-Agent": "CamVanish",
                                                          "Accept": "application/vnd.github+json"})
            with urllib.request.urlopen(req, timeout=5) as r:
                tag = json.load(r).get("tag_name", "")
            if newer(tag):
                self.result = tag
        except Exception:  # sem internet, GitHub fora, limite de consultas: só não avisa
            pass
