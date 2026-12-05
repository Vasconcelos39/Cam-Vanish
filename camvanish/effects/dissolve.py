from functools import lru_cache

import cv2
import numpy as np

from ..compose import blend, fit_background

DURATION = 3.5
_GLOW = (150, 135, 60, 0)  # brilho ciano somado na borda (BGR)
BAND = 0.025  # largura da transição de cada pixel (fração do campo); menor = borda mais fina


@lru_cache(maxsize=4)
def _field(h, w):
    rng = np.random.default_rng(7)
    noise = cv2.resize(rng.random((max(1, h // 16), max(1, w // 16))).astype(np.float32), (w, h))
    noise = cv2.GaussianBlur(noise, (0, 0), 3)
    noise = (noise - noise.min()) / (np.ptp(noise) + 1e-6)
    height = np.linspace(1, 0, h, dtype=np.float32)[:, None]  # base = 0, some primeiro
    v = 0.65 * height + 0.35 * noise
    return (v - v.min()) / (np.ptp(v) + 1e-6)


def render(frame, mask, background, t):
    if t <= 0:
        return frame
    h, w = mask.shape
    hidden = np.clip((t * (1 + BAND * 1.5) - _field(h, w)) / BAND, 0, 1)
    out = blend(frame, fit_background(background, (h, w)), mask * hidden)
    glow = min(1.0, (0.9 - t) / 0.25)  # apaga no fim, quando só sobram ilhas pequenas (viravam pontinhos)
    if glow > 0:
        edge = ((mask > 0.5) & (hidden > 0) & (hidden < 0.6)).astype(np.uint8)  # só a frente da borda
        cv2.add(out, tuple(c * glow for c in _GLOW), dst=out, mask=edge)
    return out
