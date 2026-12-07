from functools import lru_cache

import cv2
import numpy as np

from ..compose import blend, fit_background
from ..gesture import v_sign

GESTURE = v_sign

DURATION = 3.5
BAND = 0.025  # largura da transição de cada pixel (fração do campo); menor = borda mais fina
NOISE = 0.22  # quanto o ruído bagunça a frente (0 = linha reta subindo, 1 = só bolhas)
GLOW_BAND = 0.05  # altura do brilho acima da borda (fração do campo)
_GLOW = (255, 220, 120, 0)  # cor do brilho da borda (BGR, ciano)


@lru_cache(maxsize=4)
def _field(h, w):
    rng = np.random.default_rng(7)
    noise = cv2.resize(rng.random((max(1, h // 10), max(1, w // 10))).astype(np.float32), (w, h))
    noise = cv2.GaussianBlur(noise, (0, 0), 2)
    noise = (noise - noise.min()) / (np.ptp(noise) + 1e-6)
    height = np.linspace(1, 0, h, dtype=np.float32)[:, None]  # base = 0, some primeiro
    v = (1 - NOISE) * height + NOISE * noise
    return (v - v.min()) / (np.ptp(v) + 1e-6)


def render(frame, mask, background, t):
    if t <= 0:
        return frame
    h, w = mask.shape
    ahead = _field(h, w) - t * (1 + BAND * 1.5)  # > 0: pixel ainda visível; quanto falta pra sumir
    hidden = np.clip(-ahead / BAND, 0, 1)
    out = blend(frame, fit_background(background, (h, w)), mask * hidden)
    fade = min(1.0, (0.92 - t) / 0.2)  # apaga no fim, quando só sobram ilhas pequenas
    if fade <= 0:
        return out
    # o brilho só existe numa faixa de linhas perto da borda: calcula só ali (3× mais rápido)
    rows = np.flatnonzero(((ahead > -BAND) & (ahead < GLOW_BAND)).any(axis=1))
    if not len(rows):
        return out
    y0, y1 = max(0, rows[0] - 8), min(h, rows[-1] + 9)
    a, hd, m = ahead[y0:y1], hidden[y0:y1], mask[y0:y1]
    # frente de energia: acende quem está prestes a sumir, esmaecendo pra cima
    weight = np.clip(1 - np.maximum(a, 0) / GLOW_BAND, 0, 1) * (1 - hd) * m * (0.75 * fade)
    weight = cv2.GaussianBlur(weight, (0, 0), 2) * m  # traço vira luz, sem vazar pra fora da pessoa
    roi = out[y0:y1]
    out[y0:y1] = cv2.blendLinear(cv2.add(roi, _GLOW), roi, weight, 1 - weight)
    return out
