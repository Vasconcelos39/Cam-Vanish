"""Cada efeito é um módulo com: render(frame, mask, bg, t), DURATION, GESTURE(mãos, testa) e, se precisar,
start(), HOLD (segundos segurando o gesto) e NEEDS_FACE (liga o detector de rosto)."""
from . import dissolve, goku, naruto, particles

EFFECTS = {"vanish": dissolve, "particles": particles, "naruto": naruto, "goku": goku}
ORDER = list(EFFECTS)
