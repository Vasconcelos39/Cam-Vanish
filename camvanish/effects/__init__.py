from . import dissolve, particles

EFFECTS = {
    "vanish": (dissolve.render, dissolve.DURATION),
    "particles": (particles.render, particles.DURATION),
}
ORDER = list(EFFECTS)
