from functools import lru_cache

import cv2
import numpy as np

from ..compose import blend, fit_background

DURATION = 2.0
CELL = 10  # tamanho do fragmento em px
# shortcut: pintar fragmentos custa ~30 ms no pico com pessoa grande em 720p; se travar, desenhar em meia resolução
SPAN = 0.35  # quanto do t cada fragmento leva pra sumir; start máx (0.65) + SPAN = 1 → nada sobra em t=1
_PALETTE = np.array([(255, 200, 80), (80, 180, 255), (255, 90, 200)], np.float32)
_OFF = np.arange(CELL)


@lru_cache(maxsize=4)
def _cells(h, w):
    rng = np.random.default_rng(11)
    rows, cols = -(-h // CELL), -(-w // CELL)
    x = (np.arange(cols) * CELL + CELL / 2) / w
    start = 0.55 * (1 - x)[None, :] + 0.1 * rng.random((rows, cols))  # lado direito sai primeiro
    speed = rng.uniform(0.6, 1.4, (rows, cols))
    color = _PALETTE[rng.integers(0, len(_PALETTE), (rows, cols))]
    return start, speed, color


def render(frame, mask, background, t):
    if t <= 0:
        return frame
    h, w = mask.shape
    start, speed, color = _cells(h, w)
    rows, cols = start.shape
    p = np.clip((t - start) / SPAN, 0, 1)
    gone = cv2.resize((p > 0).astype(np.float32), (cols * CELL, rows * CELL), interpolation=cv2.INTER_NEAREST)[:h, :w]
    out = blend(frame, fit_background(background, (h, w)), mask * gone)

    cover = cv2.resize(mask, (cols, rows), interpolation=cv2.INTER_AREA)
    r, c = np.nonzero((p > 0) & (p < 1) & (cover > 0.3))
    if not len(r):
        return out
    # recorta cada célula ativa como um bloco CELL×CELL (borda repetida se o frame não for múltiplo de CELL)
    padded = np.pad(frame, ((0, rows * CELL - h), (0, cols * CELL - w), (0, 0)), mode="edge")
    blocks = padded.reshape(rows, CELL, cols, CELL, 3)[r, :, c].astype(np.float32)  # (N, CELL, CELL, 3)
    pi, v = p[r, c], speed[r, c]
    k = pi[:, None, None, None]
    blocks += (color[r, c][:, None, None, :] - blocks) * 0.5 * k

    ys = (r * CELL - pi * 0.05 * h * (v - 1)).astype(int)
    xs = (c * CELL + pi * 0.35 * w * v).astype(int)
    inside = (ys >= 0) & (ys + CELL <= h) & (xs >= 0) & (xs + CELL <= w)  # fragmento que encosta na borda some
    ys, xs, blocks, k = ys[inside], xs[inside], blocks[inside], k[inside]
    lin = (ys[:, None, None] + _OFF[None, :, None]) * w + xs[:, None, None] + _OFF[None, None, :]
    flat = out.reshape(-1, 3)
    dst = flat[lin].astype(np.float32)
    flat[lin] = (dst + (blocks - dst) * (1 - k)).astype(np.uint8)
    return out
