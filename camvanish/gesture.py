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


def v_sign(hands, face=None):
    return any(is_v_sign(h) for h in hands)


def _palm(hand):
    pts = [hand[i] for i in (0, 5, 9, 13, 17)]
    return (sum(p[0] for p in pts) / 5, sum(p[1] for p in pts) / 5)


def palms_together(hands, face=None):
    """Duas mãos abertas com as palmas coladas (selo de mãos do Naruto)."""
    full = [h for h in hands if len(h) >= 21]
    if len(full) < 2:
        return False
    a, b = full[0], full[1]
    size = (_d(a, 0, 9) + _d(b, 0, 9)) / 2
    open_hand = lambda h: _d(h, 0, 12) > 1.1 * _d(h, 0, 10) and _d(h, 0, 8) > 1.1 * _d(h, 0, 6)
    return open_hand(a) and open_hand(b) and math.dist(_palm(a), _palm(b)) < 0.9 * size


def is_two_fingers_together(hand):
    """Indicador + médio esticados e colados, anelar + mindinho dobrados."""
    if len(hand) < 21:
        return False
    up = lambda tip, pip: _d(hand, 0, tip) > 1.1 * _d(hand, 0, pip)
    down = lambda tip, pip: _d(hand, 0, tip) < _d(hand, 0, pip)
    return (up(8, 6) and up(12, 10) and down(16, 14) and down(20, 18)
            and _d(hand, 8, 12) < 1.2 * _d(hand, 5, 9))


def fingers_on_forehead(hands, face=None):
    """Dois dedos colados encostados na testa (teletransporte do Goku). face = (x, y, largura) da testa."""
    if face is None:
        return False
    fx, fy, fw = face
    for h in hands:
        if is_two_fingers_together(h):
            tip = ((h[8][0] + h[12][0]) / 2, (h[8][1] + h[12][1]) / 2)
            if math.dist(tip, (fx, fy)) < 0.6 * fw:
                return True
    return False


class GestureTrigger:
    def __init__(self, hold=0.2, cooldown=1.5):
        self.hold, self.cooldown = hold, cooldown  # segundos segurando / entre disparos
        self._since = None
        self._armed = True
        self._last = -math.inf

    def feed(self, hands, now, detect=v_sign, face=None, hold=None):
        if not detect(hands, face):
            self._since, self._armed = None, True
            return False
        if self._since is None:
            self._since = now
        hold = self.hold if hold is None else hold
        if self._armed and now - self._since >= hold - 1e-9 and now - self._last >= self.cooldown:
            self._armed, self._last = False, now
            return True
        return False
