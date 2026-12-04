import math


def _d(hand, a, b):
    return math.dist(hand[a], hand[b])


def is_v_sign(hand):
    """Indicador + médio esticados e abertos, anelar + mindinho dobrados."""
    if len(hand) < 21:
        return False
    up = lambda tip, pip: _d(hand, 0, tip) > 1.1 * _d(hand, 0, pip)
    down = lambda tip, pip: _d(hand, 0, tip) < _d(hand, 0, pip)
    return (up(8, 6) and up(12, 10) and down(16, 14) and down(20, 18)
            and _d(hand, 8, 12) > 1.3 * _d(hand, 5, 9))


class GestureTrigger:
    def __init__(self, hold_frames=5, cooldown=1.5):
        self.hold_frames, self.cooldown = hold_frames, cooldown
        self._held = 0
        self._armed = True
        self._last = -math.inf

    def feed(self, hands, now):
        if not any(is_v_sign(h) for h in hands):
            self._held, self._armed = 0, True
            return False
        self._held += 1
        if self._armed and self._held >= self.hold_frames and now - self._last >= self.cooldown:
            self._armed, self._last = False, now
            return True
        return False
