"""Cada efeito é um módulo com: render(frame, mask, bg, t), DURATION, GESTURE e, se precisar, start()."""
from . import dissolve, naruto, particles

EFFECTS = {"vanish": dissolve, "particles": particles, "naruto": naruto}
ORDER = list(EFFECTS)
