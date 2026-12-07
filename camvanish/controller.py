from .compose import apply_gain, expand_with_difference, exposure_gain, fit_background
from .effects import EFFECTS, ORDER
from .state import Phase, VanishState


class Controller:
    def __init__(self, effect="vanish"):
        self._effect = effect
        self.state = VanishState(EFFECTS[effect].DURATION)
        self._background = None
        self._gain = None

    @property
    def effect(self):
        return self._effect

    @property
    def has_background(self):
        return self._background is not None

    def set_background(self, img):
        self._background = img
        self._gain = None

    def next_effect(self):
        if self.state.phase is Phase.VISIBLE:
            self._effect = ORDER[(ORDER.index(self._effect) + 1) % len(ORDER)]
            self.state.duration = EFFECTS[self._effect].DURATION
        return self._effect

    def trigger(self, now):
        if not self.has_background:
            return False
        mod = EFFECTS[self._effect]
        if self.state.phase is Phase.VISIBLE and hasattr(mod, "start"):
            mod.start()  # efeito com memória (ex.: onde o tronco fica) começa do zero
        self.state.toggle(now)
        return True

    def reset(self, now):
        self.state.reset(now)

    def phase(self, now):
        return self.state.update(now)[0]

    def render(self, frame, mask, now):
        phase, t = self.state.update(now)
        if phase is Phase.VISIBLE or not self.has_background:
            return frame
        bg = fit_background(self._background, frame.shape[:2])
        self._gain = exposure_gain(frame, bg, mask, self._gain)
        bg = apply_gain(bg, self._gain)
        mask = expand_with_difference(frame, bg, mask)
        return EFFECTS[self._effect].render(frame, mask, bg, t)
