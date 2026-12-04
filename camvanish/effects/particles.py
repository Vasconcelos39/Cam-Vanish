from functools import lru_cache

import cv2
import numpy as np

from ..compose import blend, fit_background

DURATION = 2.0
CELL = 10
SPAN = 0.35  # quanto do t cada fragmento leva pra sumir; start máx (0.65) + SPAN = 1 → nada sobra em t=1
_PALETTE = np.array([(255, 200, 80), (80, 180, 255), (255, 90, 200)], np.float32)


@lru_cache(maxsize=4)
def _cells(h, w):
    rng = np.random.default_rng(11)
    rows, cols = -(-h // CELL), -(-w // CELL)
    x = (np.arange(cols) * CELL + CELL / 2) / w
    start = 0.55 * (1 - x)[None, :] + 0.1 * rng.random((rows, cols))  # lado direito sai primeiro
    speed = rng.uniform(0.6, 1.4, (rows, cols))
    color = rng.integers(0, len(_PALETTE), (rows, cols))
    return start, speed, color


def render(frame, mask, background, t):
    if t <= 0:
        return frame
    h, w = mask.shape
    start, speed, color = _cells(h, w)
    p = np.clip((t - start) / SPAN, 0, 1)
    gone = cv2.resize((p > 0).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    out = blend(frame, fit_background(background, (h, w)), mask * gone).astype(np.float32)

    cover = cv2.resize(mask, (start.shape[1], start.shape[0]), interpolation=cv2.INTER_AREA)
    # shortcut: laço em Python por fragmento (~milhares/frame); vetorizar se o FPS cair
    for r, c in zip(*np.nonzero((p > 0) & (p < 1) & (cover > 0.3))):
        pi, v = p[r, c], speed[r, c]
        y0, x0 = r * CELL, c * CELL
        block = frame[y0:y0 + CELL, x0:x0 + CELL].astype(np.float32)
        block += (_PALETTE[color[r, c]] - block) * 0.5 * pi
        y = int(y0 - pi * 0.05 * h * (v - 1))
        x = int(x0 + pi * 0.35 * w * v)
        bh, bw = block.shape[:2]
        if x >= w or y >= h or y + bh <= 0:
            continue
        ys, xs = max(0, y), max(0, x)
        ye, xe = min(h, y + bh), min(w, x + bw)
        src = block[ys - y:ye - y, xs - x:xe - x]
        out[ys:ye, xs:xe] += (src - out[ys:ye, xs:xe]) * (1 - pi)
    return out.astype(np.uint8)
