from enum import Enum


class Phase(Enum):
    VISIBLE = "visible"
    VANISHING = "vanishing"
    HIDDEN = "hidden"
    RETURNING = "returning"


class VanishState:
    """t = quanto a pessoa está sumida (0 = inteira, 1 = invisível)."""

    def __init__(self, duration):
        self.duration = duration
        self.phase = Phase.VISIBLE
        self.t = 0.0
        self._start = 0.0
        self._t0 = 0.0

    def _go(self, phase, now):
        self.phase, self._start, self._t0 = phase, now, self.t

    def toggle(self, now):
        if self.phase is Phase.VISIBLE:
            self._go(Phase.VANISHING, now)
        elif self.phase is Phase.HIDDEN:
            self._go(Phase.RETURNING, now)

    def reset(self, now):
        if self.phase in (Phase.VANISHING, Phase.HIDDEN):
            self.update(now)
            self._go(Phase.RETURNING, now)

    def update(self, now):
        step = (now - self._start) / self.duration
        if self.phase is Phase.VANISHING:
            self.t = min(1.0, self._t0 + step)
            if self.t >= 1.0:
                self.phase = Phase.HIDDEN
        elif self.phase is Phase.RETURNING:
            self.t = max(0.0, self._t0 - step)
            if self.t <= 0.0:
                self.phase = Phase.VISIBLE
        return self.phase, self.t
