"""Teletransporte: a silhueta vira luz, é espremida numa linha vertical e some entre linhas de velocidade."""
from functools import lru_cache

import cv2
import numpy as np

from ..compose import blend, fit_background
from ..gesture import fingers_on_forehead

NAME = "Goku"
HINT = "Indicador e médio colados na testa"
DURATION = 1.0
GESTURE = fingers_on_forehead
NEEDS_FACE = True
SOUND = "zap"
HOLD = 1.0  # segundos com os dedos na testa (como no anime: concentrando o ki)
SQUEEZE_END = 0.55  # até aqui a silhueta vira uma linha
BEAM_END = 0.75  # até aqui a linha de luz some
LINES = 28
_LIGHT = (235, 250, 255)  # branco quente (BGR)


@lru_cache(maxsize=1)
def _lines():
    rng = np.random.default_rng(13)
    return (rng.normal(0, 0.5, LINES), rng.uniform(0, 1, LINES), rng.uniform(0.25, 0.7, LINES),
            rng.uniform(2.0, 4.0, LINES), rng.integers(1, 4, LINES))


def _ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def _bbox(mask):
    cols = np.flatnonzero(mask.max(axis=0) > 0.5)
    rows = np.flatnonzero(mask.max(axis=1) > 0.5)
    if not len(cols):
        return None
    return cols[0], cols[-1] + 1, rows[0], rows[-1] + 1


@lru_cache(maxsize=8)
def _solid(shape, color):
    """Imagem de cor única (cache: criar 1280×720 a cada frame custava ~9 ms)."""
    img = np.empty((*shape, 3), np.uint8)
    img[:] = tuple(int(c) for c in color)
    return img


def _glow(img, sigma_small):
    """Desfoque grande feito em 1/4 da resolução (brilho é borrado mesmo): ~10× mais rápido."""
    h, w = img.shape
    small = cv2.resize(img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma_small), (w, h))


def _speed_lines(out, t, cx, x0, x1, y0, y1):
    env = _ease((t - 0.2) / 0.15) * (1 - _ease((t - 0.62) / 0.25))  # o "shwip": só enquanto você vira linha
    if env <= 0:
        return out
    h, w = out.shape[:2]
    off, phase, length, speed, thick = _lines()
    half = max(20, (x1 - x0)) * 0.28 * (1.2 - 0.6 * _ease(t / SQUEEZE_END))  # juntam no centro
    cx0 = int(max(0, cx - half * 2.2))  # linhas só existem perto do centro: desenha nessa faixa
    cx1 = int(min(w, cx + half * 2.2 + 1))
    if cx1 <= cx0:
        return out
    canvas = np.zeros((h, cx1 - cx0, 3), np.uint8)
    span = max(40, y1 - y0)
    for o, ph, ln, sp, th in zip(off, phase, length, speed, thick):
        x = int(cx + o * half)
        L = ln * span
        y = y1 - ((ph + sp * t) % 1.0) * (span + L)  # sobem rápido
        b = int(200 * env)
        cv2.line(canvas, (x - cx0, int(y)), (x - cx0, int(y + L)), (b, b, b), int(th), cv2.LINE_AA)
    canvas = cv2.GaussianBlur(canvas, (0, 0), 1.2)
    out[:, cx0:cx1] = cv2.add(out[:, cx0:cx1], canvas)
    return out


def render(frame, mask, background, t):
    if t <= 0:
        return frame
    h, w = mask.shape
    box = _bbox(mask)
    out = blend(frame, fit_background(background, (h, w)), mask)  # fundo onde a pessoa estava
    if box is None:
        return out
    x0, x1, y0, y1 = box
    cx = (x0 + x1) / 2

    if t < SQUEEZE_END:
        k = _ease(t / SQUEEZE_END)
        bw, bh = x1 - x0, y1 - y0
        nw = max(2, int(round(bw * (1 - 0.985 * k))))  # espreme horizontalmente
        person = cv2.resize(frame[y0:y1, x0:x1], (nw, bh), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(np.ascontiguousarray(mask[y0:y1, x0:x1]), (nw, bh), interpolation=cv2.INTER_AREA)
        light = _solid((bh, nw), _LIGHT)
        person = cv2.addWeighted(person, 1 + 0.8 * k, light, 0.45 * k, 0)  # clareia mantendo a textura
        q = max(0.0, (k - 0.6) / 0.4)
        if q > 0:
            person = cv2.addWeighted(person, 1 - q, light, q, 0)  # no fim vira luz pura
        nx0 = int(round(cx - nw / 2))
        a = np.clip(alpha, 0, 1)
        roi = out[y0:y1, nx0:nx0 + nw]
        out[y0:y1, nx0:nx0 + nw] = cv2.blendLinear(person, roi, a, 1 - a)
        # aura: brilho em volta da silhueta espremida
        pad = int(3 * (6 + 10 * k)) + 4  # a aura só existe perto do corpo: calcula só nessa faixa
        rx0, rx1 = max(0, nx0 - pad), min(w, nx0 + nw + pad)
        ry0, ry1 = max(0, y0 - pad), min(h, y1 + pad)
        body = np.zeros((ry1 - ry0, rx1 - rx0), np.float32)
        body[y0 - ry0:y1 - ry0, nx0 - rx0:nx0 - rx0 + nw] = a
        halo = _glow(body, (6 + 10 * k) / 4) * (1.2 * k)
        halo = np.clip(halo * (1 - body), 0, 0.85)  # só por fora: dentro fica a textura
        roi = out[ry0:ry1, rx0:rx1]
        out[ry0:ry1, rx0:rx1] = cv2.blendLinear(_solid(halo.shape, (255, 245, 225)), roi, halo, 1 - halo)
    elif t < BEAM_END:  # sobrou só a linha de luz, que apaga
        fade = 1 - _ease((t - SQUEEZE_END) / (BEAM_END - SQUEEZE_END))
        bx0, bx1 = max(0, int(cx) - 48), min(w, int(cx) + 49)  # a coluna só ocupa essa faixa
        beam = np.zeros((h, bx1 - bx0), np.float32)
        cv2.line(beam, (int(cx) - bx0, int(y0)), (int(cx) - bx0, int(y1)), 1.0, 6)
        beam = np.clip(_glow(beam, 7 / 4) * 3.0 * fade, 0, 1)
        roi = out[:, bx0:bx1]
        out[:, bx0:bx1] = cv2.blendLinear(_solid(beam.shape, (255, 255, 255)), roi, beam, 1 - beam)
    return _speed_lines(out, t, cx, x0, x1, y0, y1)
