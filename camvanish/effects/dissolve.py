"""Camuflagem: a pessoa fica transparente de cima pra baixo, com distorção tipo ar quente na transição."""
from functools import lru_cache

import cv2
import numpy as np

from ..compose import blend, fit_background
from ..gesture import v_sign

GESTURE = v_sign

NAME = "Vanish"
HINT = "Faça V com o indicador e o médio afastados"
DURATION = 3.0
SOFT = 0.22  # largura da faixa de transição (fração do campo): maior = transparência mais gradual
NOISE = 0.15  # irregularidade da frente que desce
WARP = 9.0  # força da distorção em px (na resolução 1280)
_RIM = (40, 40, 40, 0)  # leve brilho na borda de refração


@lru_cache(maxsize=4)
def _field(h, w):
    """Ordem em que cada pixel some: 0 = topo (primeiro), 1 = base (por último)."""
    rng = np.random.default_rng(7)
    noise = cv2.resize(rng.random((max(1, h // 24), max(1, w // 24))).astype(np.float32), (w, h),
                       interpolation=cv2.INTER_CUBIC)
    noise = cv2.GaussianBlur(noise, (0, 0), 6)
    noise = (noise - noise.min()) / (np.ptp(noise) + 1e-6)
    height = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    v = (1 - NOISE) * height + NOISE * noise
    return (v - v.min()) / (np.ptp(v) + 1e-6)


@lru_cache(maxsize=4)
def _ripples(h, w):
    """Dois campos suaves em [-1, 1] (deslocamento x e y) e a grade de coordenadas base."""
    rng = np.random.default_rng(21)
    fields = []
    for _ in range(2):
        n = cv2.resize(rng.random((max(2, h // 40), max(2, w // 40))).astype(np.float32), (w, h * 2),
                       interpolation=cv2.INTER_CUBIC)  # altura dupla: rola pra animar
        n = cv2.GaussianBlur(n, (0, 0), 8)
        fields.append((n - n.mean()) / (np.abs(n - n.mean()).max() + 1e-6))
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return fields[0], fields[1], gx, gy


def render(frame, mask, background, t):
    if t <= 0:
        return frame
    h, w = mask.shape
    if t >= 1:  # sumiu por completo: só o fundo, sem calcular animação
        return blend(frame, fit_background(background, (h, w)), mask)
    hidden = np.clip((t * (1 + SOFT) - _field(h, w)) / SOFT, 0, 1)
    hidden = hidden * hidden * (3 - 2 * hidden)  # transição suave
    out = blend(frame, fit_background(background, (h, w)), mask * hidden)

    # distorção só onde a pessoa está e no meio da transição (some sozinha quando tudo ficou invisível)
    band = 4 * hidden * (1 - hidden) * mask
    rows = np.flatnonzero(band.max(axis=1) > 0.02)
    if not len(rows):
        return out
    y0, y1 = max(0, rows[0] - 12), min(h, rows[-1] + 13)
    nx, ny, gx, gy = _ripples(h, w)
    roll = int(t * h * 0.6) % h  # campo rola pra cima: o "ar quente" se mexe
    amp = WARP * w / 1280 * band[y0:y1]
    mx = gx[y0:y1] + nx[roll + y0:roll + y1] * amp
    my = gy[y0:y1] + ny[roll + y0:roll + y1] * amp
    warped = cv2.remap(out, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    rim = np.clip(band[y0:y1] * 1.2, 0, 1)
    out[y0:y1] = cv2.blendLinear(cv2.add(warped, _RIM), warped, rim * 0.6, 1 - rim * 0.6)
    return out
