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


def v_sign(hands):
    return any(is_v_sign(h) for h in hands)


def _palm(hand):
    pts = [hand[i] for i in (0, 5, 9, 13, 17)]
    return (sum(p[0] for p in pts) / 5, sum(p[1] for p in pts) / 5)


def palms_together(hands):
    """Duas mãos abertas com as palmas coladas (selo de mãos do Naruto)."""
    full = [h for h in hands if len(h) >= 21]
    if len(full) < 2:
        return False
    a, b = full[0], full[1]
    size = (_d(a, 0, 9) + _d(b, 0, 9)) / 2
    open_hand = lambda h: _d(h, 0, 12) > 1.1 * _d(h, 0, 10) and _d(h, 0, 8) > 1.1 * _d(h, 0, 6)
    return open_hand(a) and open_hand(b) and math.dist(_palm(a), _palm(b)) < 0.9 * size


class GestureTrigger:
    def __init__(self, hold_frames=5, cooldown=1.5):
        self.hold_frames, self.cooldown = hold_frames, cooldown
        self._held = 0
        self._armed = True
        self._last = -math.inf

    def feed(self, hands, now, detect=v_sign):
        if not detect(hands):
            self._held, self._armed = 0, True
            return False
        self._held += 1
        if self._armed and self._held >= self.hold_frames and now - self._last >= self.cooldown:
            self._armed, self._last = False, now
            return True
        return False
