"""Cada efeito é um módulo com: render(frame, mask, bg, t), DURATION, GESTURE(mãos, testa) e, se precisar,
start(), prepare(shape), HOLD (segundos segurando o gesto), NEEDS_FACE (liga o detector de rosto)
e SOUND (nome de um som de camvanish.sound)."""
from . import dissolve, goku, itachi, naruto, particles

EFFECTS = {"vanish": dissolve, "particles": particles, "naruto": naruto, "goku": goku, "itachi": itachi}
ORDER = list(EFFECTS)
