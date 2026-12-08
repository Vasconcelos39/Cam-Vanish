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


FOREHEAD_RADIUS = 0.75  # dedos a menos de 0.75× a largura do rosto do centro da testa


def fingers_on_forehead(hands, face=None):
    """Dois dedos colados encostados na testa (teletransporte do Goku). face = (x, y, largura) da testa."""
    if face is None:
        return False
    fx, fy, fw = face
    for h in hands:
        if is_two_fingers_together(h):
            tip = ((h[8][0] + h[12][0]) / 2, (h[8][1] + h[12][1]) / 2)
            if math.dist(tip, (fx, fy)) < FOREHEAD_RADIUS * fw:
                return True
    return False


def hands_on_chest(hands, face=None):
    """As duas mãos se encostando na frente do peito (Itachi). Com rosto: abaixo do queixo."""
    full = [h for h in hands if len(h) >= 21]
    if len(full) < 2:
        return False
    a, b = full[0], full[1]
    size = (_d(a, 0, 9) + _d(b, 0, 9)) / 2
    if min(math.dist(p, q) for p in a for q in b) > 0.35 * size:
        return False  # não estão se tocando
    (ax, ay), (bx, by) = _palm(a), _palm(b)
    mx, my = (ax + bx) / 2, (ay + by) / 2
    if face is None:
        return my > 0.5
    fx, fy, fw = face
    return my > fy + 2.0 * fw and abs(mx - fx) < 1.5 * fw  # queixo fica ~1.8 larguras abaixo da testa (16:9)


def describe(hands, face=None):
    """Medidas do gesto pro modo --debug: o que bateu e o que faltou em cada mão."""
    info = {"maos": len(hands), "testa": None if face is None else tuple(round(x, 3) for x in face)}
    for n, h in enumerate(hands[:2]):
        if len(h) < 21:
            continue
        r = lambda tip, pip: round(_d(h, 0, tip) / max(_d(h, 0, pip), 1e-6), 2)  # >1.1 esticado, <1 dobrado
        tip = ((h[8][0] + h[12][0]) / 2, (h[8][1] + h[12][1]) / 2)
        info[f"m{n}"] = {
            "indicador": r(8, 6), "medio": r(12, 10), "anelar": r(16, 14), "mindinho": r(20, 18),
            "abertura": round(_d(h, 8, 12) / max(_d(h, 5, 9), 1e-6), 2),  # <1.2 colados, >1.3 V
            "dedos_testa": None if face is None else round(math.dist(tip, face[:2]) / face[2], 2),  # < FOREHEAD_RADIUS
        }
    return info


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
        self._hold_now = hold
        if self._armed and now - self._since >= hold - 1e-9 and now - self._last >= self.cooldown:
            self._armed, self._last = False, now
            return True
        return False

    def progress(self, now):
        """0..1: quanto do tempo de segurar o gesto já passou (pro anel do preview); 0 se não está fazendo."""
        if self._since is None or not self._armed:
            return 0.0
        return min(1.0, (now - self._since) / max(1e-6, getattr(self, "_hold_now", self.hold)))
