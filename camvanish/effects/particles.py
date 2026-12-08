"""Desintegração em poeira: o corpo se desfaz da direita pra esquerda e vira grãos levados pelo vento."""
from functools import lru_cache

import cv2
import numpy as np

from ..compose import blend, fit_background
from ..gesture import v_sign

GESTURE = v_sign

NAME = "Partículas"
HINT = "Faça V com o indicador e o médio afastados"
DURATION = 2.4
LIFE = 0.35  # quanto do t cada grão vive depois de se soltar; início máx (0.65) + LIFE = 1 → nada sobra em t=1
GRAINS = 30000  # candidatos a grão (só viram poeira os que caem em cima da pessoa)
_ASH = np.array((88, 96, 104), np.float32)  # cinza-cinza (BGR) que a poeira puxa


@lru_cache(maxsize=4)
def _erosion(h, w):
    """Irregularidade da frente de erosão (fixa por resolução)."""
    rng = np.random.default_rng(11)
    fine = cv2.resize(rng.random((max(2, h // 6), max(2, w // 6))).astype(np.float32), (w, h),
                      interpolation=cv2.INTER_CUBIC)
    coarse = cv2.resize(rng.random((max(2, h // 40), max(2, w // 40))).astype(np.float32), (w, h),
                        interpolation=cv2.INTER_CUBIC)
    return 0.1 * np.clip(coarse, 0, 1) + 0.05 * np.clip(fine, 0, 1)


def _start(mask):
    """Quando cada pixel se solta: a frente cruza a largura da pessoa, do lado direito pro esquerdo."""
    h, w = mask.shape
    colsum = mask.sum(axis=0)
    cols = np.flatnonzero(colsum > 0.25 * colsum.max()) if colsum.max() > 0 else []  # corpo, não as beiradas da máscara
    x0, x1 = (cols[0], cols[-1] + 1) if len(cols) else (0, w)
    x = np.clip((x1 - np.arange(w, dtype=np.float32)) / max(1, x1 - x0), 0, 1)[None, :]
    return np.clip(0.5 * x + _erosion(h, w), 0, 0.65)


@lru_cache(maxsize=4)
def _grains(h, w):
    rng = np.random.default_rng(12)
    gx = rng.integers(0, w, GRAINS)
    gy = rng.integers(0, h, GRAINS)
    return (gx, gy, rng.uniform(0.5, 1.5, GRAINS),  # velocidade do vento
            rng.uniform(-0.05, 0.25, GRAINS),  # subida
            rng.uniform(0, 2 * np.pi, GRAINS),  # fase da turbulência
            rng.integers(2, 4, GRAINS))  # tamanho em px


def render(frame, mask, background, t):
    if t <= 0:
        return frame
    h, w = mask.shape
    if t >= 1:  # sumiu por completo: só o fundo, sem calcular animação
        return blend(frame, fit_background(background, (h, w)), mask)
    start = _start(mask)
    gone = (t >= start).astype(np.float32)
    gone = cv2.GaussianBlur(gone, (3, 3), 0)  # borda da erosão sem serrilhado
    out = blend(frame, fit_background(background, (h, w)), mask * gone)

    gx, gy, speed, rise, phase, size = _grains(h, w)
    age = (t - start[gy, gx]) / LIFE
    alive = (age > 0) & (age < 1) & (mask[gy, gx] > 0.5)
    if not alive.any():
        return out
    gx, gy, speed, rise, phase, size, age = (a[alive] for a in (gx, gy, speed, rise, phase, size, age))
    ease = 1 - (1 - age) ** 2  # sai rápido e desacelera
    px = gx + ease * speed * 0.32 * w + np.sin(phase + age * 7) * 0.012 * w
    py = gy - ease * rise * h + np.cos(phase + age * 5) * 0.01 * h
    color = frame[gy, gx].astype(np.float32)
    color += (_ASH - color) * (0.15 + 0.45 * age)[:, None]  # vira cinza enquanto voa
    alpha = ((1 - age) ** 1.3)[:, None]
    for dy in range(3):  # grão de 1 a 3 px: desenha os deslocamentos que cabem no tamanho de cada um
        for dx in range(3):
            sel = (size > max(dx, dy))
            x = (px[sel] + dx).astype(int)
            y = (py[sel] + dy).astype(int)
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            x, y = x[ok], y[ok]
            dst = out[y, x].astype(np.float32)
            a = alpha[sel][ok]
            out[y, x] = (dst + (color[sel][ok] - dst) * a).astype(np.uint8)
    return out
