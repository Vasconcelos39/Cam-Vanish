"""Itachi: o corpo se desfaz em corvos, a sala fica tingida de tinta vermelha e o Sharingan aparece no alto.

Tudo é função de t (0 = inteiro, 1 = sumido), então a volta é o mesmo filme ao contrário:
os corvos voltam e remontam a silhueta, e o vermelho some.
"""
from functools import lru_cache
import math

import cv2
import numpy as np

from ..compose import blend, fit_background
from ..gesture import hands_on_chest

NAME = "Itachi"
HINT = "Encoste as duas mãos na frente do peito"
DURATION = 3.5
GESTURE = hands_on_chest
NEEDS_FACE = True  # o rosto diz onde fica o peito
SOUND = "flutter"
HOLD = 0.3
CROWS = 90
BIG = 4
FEATHERS = 36
BODY_END = 0.7  # até aqui o corpo inteiro já virou corvo
RED = 0.7  # força do vermelho com você sumido
EDGE = 0.035  # largura (em t) da borda de tinta onde o corpo está se desfazendo

_INK = (22, 16, 20)  # preto do corvo (BGR)
_SHINE = (78, 62, 66)  # reflexo do cel-shading
_EYE = (40, 30, 230)

_snap = None


def start():
    global _snap
    _snap = None


def _ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def _noise(h, w, seed, scales):
    rng = np.random.default_rng(seed)
    n = np.zeros((h, w), np.float32)
    for (sy, sx), wgt in scales:
        small = rng.random((max(2, h // sy), max(2, w // sx))).astype(np.float32)
        n += wgt * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return (n - n.min()) / (n.max() - n.min() + 1e-6)


@lru_cache(maxsize=2)
def _delay(h, w):
    """Quando cada pedaço do corpo vira corvo: manchas orgânicas, não quadradinhos."""
    n = _noise(h, w, 7, (((90, 90), 0.6), ((30, 30), 0.3), ((10, 10), 0.1)))
    return 0.03 + n * (BODY_END - 0.06)


@lru_cache(maxsize=2)
def _delay8(h, w):
    return (_delay(h, w) * 255).astype(np.uint8)


def prepare(shape):
    """Chamado quando o fundo é capturado: gera as texturas antes, pra o efeito não engasgar no começo."""
    h, w = shape[:2]
    _delay8(h, w)
    _red_alpha(h, w, round(RED, 2))
    for step in range(36):  # todas as posições do Sharingan girando
        _eye_sprite(max(8, int(h * 0.055)), step)


@lru_cache(maxsize=2)
def _ink(h, w):
    """Textura de tinta (0..1): manchas + pinceladas horizontais."""
    return 0.6 * _noise(h, w, 3, (((40, 40), 0.7), ((10, 10), 0.3))) + 0.4 * _noise(h, w, 4, (((6, 90), 1.0),))


# cinza (0.11 B + 0.59 G + 0.3 R) jogado em cada canal: a sala vira sangue, claro = vermelho vivo
_TO_RED = np.array([[0.11 * k, 0.59 * k, 0.3 * k, off] for k, off in ((0.09, 0), (0.06, 0), (0.86, 35))], np.float32)


@lru_cache(maxsize=4)
def _red_alpha(h, w, s):
    a = ((0.45 + 0.55 * _ink(h, w)) * s).astype(np.float32)
    return a, 1 - a


def _redden(img, s):
    s = round(s, 2)  # cache: sumido, o vermelho é sempre o mesmo e não recalcula nada
    if s <= 0:
        return img
    h, w = img.shape[:2]
    a, rest = _red_alpha(h, w, s)
    return cv2.blendLinear(cv2.transform(img, _TO_RED), img, a, rest)


def _make_snap(mask):
    """Fotografa a silhueta no começo: de onde sai cada corvo e quando."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask[::8, ::8] > 0.5)
    rng = np.random.default_rng(17)
    delay = _delay(h, w)
    if not len(xs):
        cx, cy = w / 2, h / 2
        ox, oy = rng.uniform(0, w, CROWS), rng.uniform(0, h, CROWS)
    else:
        pick = rng.integers(0, len(xs), CROWS)
        ox, oy = xs[pick] * 8.0 + rng.uniform(0, 8, CROWS), ys[pick] * 8.0 + rng.uniform(0, 8, CROWS)
        cx, cy = xs.mean() * 8, ys.mean() * 8
    birth = delay[np.clip(oy.astype(int), 0, h - 1), np.clip(ox.astype(int), 0, w - 1)]
    away = np.stack([ox - cx, oy - cy], 1) / max(w, h) * 3
    ang = rng.uniform(-0.6, 0.6, CROWS)
    direction = away + np.stack([np.sin(ang), -1.2 * np.cos(ang)], 1)  # pra fora e pra cima
    direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-6
    big = []
    for i in range(BIG):  # corvos grandes cruzando na frente da câmera
        side = 1 if i % 2 else -1
        big.append(((w / 2 - side * w * 0.75, h * rng.uniform(0.55, 1.0)),
                    (w / 2 + side * w * 0.75, h * rng.uniform(-0.1, 0.35)),
                    0.08 + i * 0.13, rng.uniform(0.18, 0.26) * h, rng.uniform(-0.25, 0.25)))
    return {
        "shape": (h, w), "o": np.stack([ox, oy], 1), "birth": birth, "dir": direction,
        "dist": rng.uniform(0.6, 1.1, CROWS) * math.hypot(w, h), "fly": rng.uniform(0.3, 0.5, CROWS),
        "curve": rng.uniform(-0.3, 0.3, CROWS), "size": rng.uniform(0.035, 0.065, CROWS) * h,
        "flap": rng.uniform(0, 1, CROWS), "big": big,
        "feather": (rng.integers(0, CROWS, FEATHERS), rng.uniform(0.02, 0.2, FEATHERS),
                    rng.uniform(0, 2 * math.pi, FEATHERS)),
    }


# corvo de perfil virado pra +x, envergadura ~2 (escala = tamanho em px)
_BODY = np.array([(0.5, -0.06), (0.32, -0.16), (0.12, -0.19), (-0.1, -0.17), (-0.38, -0.08), (-0.62, -0.12),
                  (-0.8, -0.17), (-0.76, -0.04), (-0.84, 0.02), (-0.78, 0.08), (-0.84, 0.14), (-0.6, 0.1),
                  (-0.4, 0.1), (-0.15, 0.16), (0.1, 0.16), (0.32, 0.1)])
_HEAD = np.array([(0.32, -0.16), (0.48, -0.22), (0.6, -0.15), (0.84, -0.06), (0.6, -0.03), (0.5, 0.06), (0.32, 0.1)])
_BACK = np.array([(0.42, -0.17), (0.1, -0.17), (-0.3, -0.1), (0.0, -0.11), (0.3, -0.12)])  # brilho nas costas


_WING = [(0.16, -0.02), (0.12, 0.25), (0.04, 0.5), (-0.08, 0.75), (-0.22, 0.95), (-0.3, 1.0),  # borda da frente
         (-0.33, 0.88), (-0.4, 0.86), (-0.4, 0.74), (-0.47, 0.7), (-0.45, 0.58), (-0.52, 0.52),  # penas da ponta
         (-0.47, 0.4), (-0.5, 0.3), (-0.4, 0.2), (-0.38, 0.08), (-0.26, -0.02)]


_WX, _WF = np.array(_WING).T
_OUT = _WF > 0  # pontos que sobem/descem com a batida (o resto é a raiz da asa)


def _wing(flap):
    ty = -0.95 * flap  # ponta da asa: em cima com flap=1, embaixo com flap=-1
    x = np.where(_OUT, _WX - 0.12 * flap * _WF ** 2, _WX)  # asa subindo arqueia pra trás
    y = np.where(_OUT, _WF * ty, _WF - 0.04)
    return np.stack([x, y], 1)


_N = [len(_WING), len(_BODY), len(_HEAD), len(_BACK), len(_WING), 1]
_CUTS = np.cumsum(_N)[:-1]


def _crow(img, x, y, size, flap, dx, dy):
    if size < 2:
        return
    far = _wing(flap * 0.8 + 0.1) * 0.85  # asa de trás, menor e mais escura
    pts = np.concatenate([far, _BODY, _HEAD, _BACK, _wing(flap), [(0.55, -0.12)]]) * size
    if dx < 0:
        pts[:, 0] *= -1  # voando pra esquerda: espelha em vez de virar de cabeça pra baixo
    a = max(-0.7, min(0.7, math.atan2(dy, abs(dx) + 1e-6))) * (1 if dx >= 0 else -1)
    c, s = math.cos(a), math.sin(a)
    pts = (pts @ np.array([[c, s], [-s, c]]) + (x, y)).astype(np.int32)  # tudo numa conta só
    far, body, head, back, wing, eye = np.split(pts, _CUTS)
    cv2.fillPoly(img, [far], (12, 8, 10), cv2.LINE_AA)
    cv2.fillPoly(img, [body, head], _INK, cv2.LINE_AA)
    cv2.fillPoly(img, [back], _SHINE, cv2.LINE_AA)
    cv2.fillPoly(img, [wing], _INK, cv2.LINE_AA)
    cv2.circle(img, (int(eye[0][0]), int(eye[0][1])), max(1, int(size * 0.035)), _EYE, -1, cv2.LINE_AA)


def _small_crows(out, t, snap):
    o, d = snap["o"], snap["dir"]
    for i in range(CROWS):
        tau = (t - snap["birth"][i]) / snap["fly"][i]
        if tau <= 0 or tau >= 1.1:
            continue

        def pos(tt):
            go = snap["dist"][i] * tt ** 1.5  # sai devagar e acelera
            side = snap["curve"][i] * math.sin(math.pi * min(tt, 1)) * snap["dist"][i]
            return o[i] + d[i] * go + np.array([-d[i][1], d[i][0]]) * side

        p, q = pos(tau), pos(tau + 0.02)
        size = snap["size"][i] * (0.35 + 0.65 * _ease(tau / 0.25))  # nasce pequeno do corpo
        flap = math.sin(2 * math.pi * (tau * 6 + snap["flap"][i]))
        _crow(out, p[0], p[1], size, flap, q[0] - p[0], q[1] - p[1])


def _big_crows(out, t, snap):
    for start, end, t0, size, bend in snap["big"]:
        tau = (t - t0) / 0.4
        if tau <= 0 or tau >= 1:
            continue
        (sx, sy), (ex, ey) = start, end

        def pos(tt):
            x = sx + (ex - sx) * tt
            y = sy + (ey - sy) * tt + bend * size * 4 * math.sin(math.pi * tt)
            return x, y

        x, y = pos(tau)
        nx, ny = pos(tau + 0.02)
        _crow(out, x, y, size, math.sin(2 * math.pi * tau * 2.5), nx - x, ny - y)


def _feathers(out, t, snap):
    idx, lag, rot = snap["feather"]
    for i, lg, r in zip(idx, lag, rot):
        tau = (t - snap["birth"][i] - lg) / 0.5
        if tau <= 0 or tau >= 1:
            continue
        x0, y0 = snap["o"][i]
        s = snap["size"][i] * 0.4
        x = x0 + math.sin(tau * 9 + r) * s * 1.5 + snap["dir"][i][0] * s * 3 * tau
        y = y0 + tau * s * 6  # cai devagar balançando
        ang = math.degrees(r + math.sin(tau * 9 + r) * 0.8)
        cv2.ellipse(out, (int(x), int(y)), (max(2, int(s)), max(1, int(s * 0.28))), ang, 0, 360, _INK, -1,
                    cv2.LINE_AA)


@lru_cache(maxsize=80)
def _eye_sprite(r, angle_step):
    """Um olho Sharingan (BGR, alfa), desenhado em 2× e reduzido pra borda ficar lisa."""
    R = 2 * r
    W, H = int(4.2 * R), int(2.6 * R)
    img = np.zeros((H, W, 3), np.uint8)
    alpha = np.zeros((H, W), np.uint8)
    cx, cy = W // 2, H // 2
    xs = np.linspace(-2.0 * R, 2.0 * R, 40)
    up = [(cx + x, cy - 1.15 * R * (1 - (x / (2.0 * R)) ** 2) ** 0.9) for x in xs]
    lo = [(cx + x, cy + 0.95 * R * (1 - (x / (2.0 * R)) ** 2) ** 1.1) for x in xs[::-1]]
    almond = np.array(up + lo, np.int32)
    cv2.fillPoly(alpha, [almond], 255, cv2.LINE_AA)
    cv2.fillPoly(img, [almond], (215, 220, 235), cv2.LINE_AA)
    iris = np.zeros_like(img)
    cv2.circle(iris, (cx, cy), int(R), (20, 20, 205), -1, cv2.LINE_AA)
    cv2.circle(iris, (cx, cy), int(R * 0.98), (10, 10, 120), max(2, R // 14), cv2.LINE_AA)  # borda escura da íris
    cv2.circle(iris, (cx, cy), int(R * 0.58), (15, 10, 90), max(2, R // 22), cv2.LINE_AA)  # anel dos tomoe
    cv2.circle(iris, (cx, cy), int(R * 0.2), (10, 8, 10), -1, cv2.LINE_AA)
    a0 = angle_step * 2 * math.pi / 36
    for k in range(3):  # três tomoe (vírgulas) girando
        a = a0 + k * 2 * math.pi / 3
        px, py = cx + 0.58 * R * math.cos(a), cy + 0.58 * R * math.sin(a)
        cv2.circle(iris, (int(px), int(py)), int(R * 0.13), (10, 8, 10), -1, cv2.LINE_AA)
        tail = [(cx + (0.58 * R + R * 0.13 * (1 - j / 6)) * math.cos(a - j * 0.11),
                 cy + (0.58 * R + R * 0.13 * (1 - j / 6)) * math.sin(a - j * 0.11)) for j in range(7)]
        tail += [(px, py)]
        cv2.fillPoly(iris, [np.array(tail, np.int32)], (10, 8, 10), cv2.LINE_AA)
    inside = np.zeros((H, W), np.uint8)
    cv2.circle(inside, (cx, cy), int(R), 255, -1, cv2.LINE_AA)
    inside = cv2.bitwise_and(inside, alpha)  # íris cortada pela pálpebra
    k = inside.astype(np.float32) / 255
    img = cv2.blendLinear(iris, img, k, 1 - k)
    cv2.polylines(img, [almond], True, (10, 8, 10), max(3, R // 8), cv2.LINE_AA)  # contorno da pálpebra
    cv2.polylines(alpha, [almond], True, 255, max(3, R // 8), cv2.LINE_AA)
    shadow = np.array(up, np.int32)
    cv2.polylines(img, [shadow], False, (10, 8, 10), max(5, R // 4), cv2.LINE_AA)  # cílio de cima mais grosso
    cv2.polylines(alpha, [shadow], False, 255, max(5, R // 4), cv2.LINE_AA)
    size = (W // 2, H // 2)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA), cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)


def _sharingan(out, t):
    env = _ease((t - 0.1) / 0.12) * (1 - _ease((t - 0.5) / 0.2))
    if env <= 0:
        return
    h, w = out.shape[:2]
    r = max(8, int(h * 0.055))
    for k, ex in enumerate((0.38, 0.62)):
        sprite, alpha = _eye_sprite(r, int(t * 36 * 2) % 36 if k == 0 else (-int(t * 36 * 2)) % 36)
        if k == 1:
            sprite, alpha = sprite[:, ::-1], alpha[:, ::-1]
        sh, sw = alpha.shape
        x0, y0 = int(w * ex - sw / 2), int(h * 0.15 - sh / 2)
        x1, y1 = min(w, x0 + sw), min(h, y0 + sh)
        bx0, by0 = max(0, x0), max(0, y0)
        if x1 <= bx0 or y1 <= by0:
            continue
        a = alpha[by0 - y0:y1 - y0, bx0 - x0:x1 - x0].astype(np.float32) * (env / 255)
        roi = out[by0:y1, bx0:x1]
        out[by0:y1, bx0:x1] = cv2.blendLinear(np.ascontiguousarray(sprite[by0 - y0:y1 - y0, bx0 - x0:x1 - x0]),
                                              roi, a, 1 - a)


@lru_cache(maxsize=4)
def _dark(shape):
    return np.full((*shape, 3), 15, np.uint8)


def render(frame, mask, background, t):
    global _snap
    if t <= 0:
        return frame
    h, w = mask.shape
    if _snap is None or _snap["shape"] != (h, w):
        _snap = _make_snap(mask)
    base = _redden(blend(frame, fit_background(background, (h, w)), mask), RED * _ease(t / 0.5))
    if t >= 1:
        return base  # sumido: só a sala vermelha
    out = base
    cols = np.flatnonzero(mask[::4].max(axis=0) > 0.01)
    rows = np.flatnonzero(mask[:, ::4].max(axis=1) > 0.01)
    if len(cols) and t < BODY_END + 0.1:  # o que sobrou do corpo: só a caixa em volta dele
        x0, x1, y0, y1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
        m = mask[y0:y1, x0:x1]
        d = _delay8(h, w)[y0:y1, x0:x1]
        v = np.arange(256, dtype=np.float32) / 255  # tabelas por valor de atraso: bem mais rápido que conta por pixel
        keep = np.clip((v - t) / 0.02, 0, 1)
        ink = np.clip(1 - np.abs(v - t) / EDGE, 0, 1) * (0.9 * (1 - _ease((t - BODY_END) / 0.1)))
        person = cv2.multiply(m, cv2.LUT(d, (keep * 255).astype(np.uint8)), dtype=cv2.CV_32F, scale=1 / 255)
        roi = cv2.blendLinear(frame[y0:y1, x0:x1], base[y0:y1, x0:x1], person, 1 - person)
        edge = cv2.multiply(m, cv2.LUT(d, (ink * 255).astype(np.uint8)), dtype=cv2.CV_32F, scale=1 / 255)
        out[y0:y1, x0:x1] = cv2.blendLinear(_dark(roi.shape[:2]), roi, edge, 1 - edge)  # borda de tinta
    _feathers(out, t, _snap)
    _small_crows(out, t, _snap)
    _big_crows(out, t, _snap)
    _sharingan(out, t)
    return out
