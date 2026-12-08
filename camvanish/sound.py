"""Sons dos efeitos, sintetizados na hora (nada de arquivo de áudio de terceiros)."""
from functools import lru_cache
from pathlib import Path
import tempfile
import wave

import numpy as np

try:
    import winsound
except ImportError:  # fora do Windows: sem som
    winsound = None

RATE = 22050


def _t(secs):
    return np.arange(int(RATE * secs)) / RATE


def _smooth(x, k):
    return np.convolve(x, np.ones(k) / k, "same")


def poof():
    """Fumaça do Naruto: sopro de ar abafado + um 'tum' grave."""
    t = _t(0.8)
    air = _smooth(np.random.default_rng(1).normal(0, 1, len(t)), 30) * 5
    air *= (1 - np.exp(-t * 90)) * np.exp(-t * 5)
    thump = np.sin(2 * np.pi * (110 - 60 * t) * t) * np.exp(-t * 14)
    return 0.7 * air + 0.6 * thump


def zap():
    """Teletransporte do Goku: um 'fiu' agudo subindo, com brilho metálico."""
    t = _t(0.5)
    f = 250 + 2800 * (t / t[-1]) ** 2
    phase = 2 * np.pi * np.cumsum(f) / RATE
    env = np.sin(np.pi * np.minimum(t / t[-1], 1)) ** 0.6
    tone = np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.15 * np.sin(3.01 * phase)
    hiss = _smooth(np.random.default_rng(2).normal(0, 1, len(t)), 3) * 0.25 * env
    return 0.5 * tone * env + hiss


def flutter():
    """Revoada do Itachi: batidas de asa (chiado em rajadas) que vão se afastando."""
    t = _t(1.6)
    beats = np.maximum(0, np.sin(2 * np.pi * 11 * t + 3 * np.sin(2 * np.pi * 1.3 * t))) ** 3
    wings = _smooth(np.random.default_rng(3).normal(0, 1, len(t)), 12) * beats * 3
    return wings * np.exp(-t * 1.6) * (1 - np.exp(-t * 30))


@lru_cache(maxsize=None)
def _file(name):
    wavedata = globals()[name]()
    pcm = (np.clip(wavedata / max(1e-6, np.abs(wavedata).max()) * 0.8, -1, 1) * 32767).astype(np.int16)
    path = Path(tempfile.gettempdir()) / f"camvanish-{name}.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(pcm.tobytes())
    return str(path)


def play(name):
    """Toca sem travar o vídeo. name=None ou sem placa de som: não faz nada."""
    if not name or winsound is None:
        return
    try:
        winsound.PlaySound(_file(name), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
    except (RuntimeError, OSError):
        pass
