from functools import lru_cache

import cv2
import numpy as np

from ..compose import blend, fit_background

DURATION = 3.5
_GLOW = np.array([255, 230, 120], np.float32)  # ciano (BGR)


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
    hidden = np.clip((t * 1.15 - _field(h, w)) / 0.08, 0, 1)
    out = blend(frame, fit_background(background, (h, w)), mask * hidden)
    edge = mask * (hidden > 0) * (hidden < 1)
    if t < 1 and edge.any():
        out = np.clip(out + edge[..., None] * _GLOW * 0.8, 0, 255).astype(np.uint8)
    return out
