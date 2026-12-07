"""Jutsu da substituição: nuvem de fumaça e, quando ela se desfaz, sobrou um tronco no lugar."""
from functools import lru_cache

import cv2
import numpy as np

from ..compose import blend, fit_background
from ..gesture import palms_together

DURATION = 2.0
GESTURE = palms_together
SWAP_START, SWAP_END = 0.22, 0.44  # pessoa vira tronco aos poucos, no auge da fumaça
SWAP = (SWAP_START + SWAP_END) / 2
PUFFS = 70

_anchor = None  # (centro x, base, altura, largura) da pessoa no começo, em fração do frame


def start():
    global _anchor
    _anchor = None


def _find_anchor(mask):
    ys, xs = np.nonzero(mask > 0.5)
    if not len(xs):
        return 0.5, 1.0, 0.8, 0.4
    h, w = mask.shape
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    return (x0 + x1) / 2 / w, (y1 + 1) / h, (y1 - y0 + 1) / h, (x1 - x0 + 1) / w


@lru_cache(maxsize=4)
def _log(hh, ww):
    """Tronco em pé: (cor BGR float32, alpha float32), com sobra pra girar."""
    rng = np.random.default_rng(3)
    cap = max(2, int(ww * 0.32))  # altura da elipse da tampa
    H, W = hh + cap, ww
    x = np.linspace(-1, 1, W, dtype=np.float32)
    shade = 0.45 + 0.55 * np.sqrt(1 - x ** 2)  # cilindro: claro no meio, escuro nas bordas
    streaks = cv2.GaussianBlur(rng.random((1, W)).astype(np.float32), (0, 0), 1.2)[0]
    grain = cv2.resize(rng.random((H // 6 + 1, W // 2 + 1)).astype(np.float32), (W, H))
    bark = (0.7 + 0.5 * streaks)[None, :] * (0.85 + 0.3 * grain)
    color = np.array((38, 72, 118), np.float32)[None, None, :] * (shade[None, :] * bark)[..., None]
    alpha = np.zeros((H, W), np.float32)
    alpha[cap // 2:] = 1
    center, axes = (W // 2, cap // 2), (W // 2 - 1, cap // 2)
    cv2.ellipse(alpha, center, axes, 0, 0, 360, 1.0, -1)
    top = np.zeros((H, W), np.uint8)
    cv2.ellipse(top, center, axes, 0, 0, 360, 255, -1)
    color[top > 0] = (120, 168, 210)  # madeira clara do corte
    for k in range(1, 5):  # anéis
        cv2.ellipse(color, center, (axes[0] * k // 5, max(1, axes[1] * k // 5)), 0, 0, 360, (80, 120, 165), 1)
    cv2.ellipse(color, center, axes, 0, 0, 360, (30, 55, 90), 2)  # casca em volta do corte
    # inclinação leve, pra não parecer recortado
    pad = int(0.15 * H)
    color = cv2.copyMakeBorder(color, 0, 0, pad, pad, cv2.BORDER_CONSTANT)
    alpha = cv2.copyMakeBorder(alpha, 0, 0, pad, pad, cv2.BORDER_CONSTANT)
    rot = cv2.getRotationMatrix2D((color.shape[1] / 2, H), 7, 1.0)
    size = (color.shape[1], H)
    color = cv2.warpAffine(color, rot, size, flags=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(cv2.warpAffine(alpha, rot, size, flags=cv2.INTER_LINEAR), (3, 3), 0)
    return color, alpha


def _paste(out, sprite, alpha, cx, bottom):
    h, w = out.shape[:2]
    sh, sw = alpha.shape
    x0, y0 = int(cx - sw / 2), int(bottom - sh)
    xs, ys = max(0, x0), max(0, y0)
    xe, ye = min(w, x0 + sw), min(h, y0 + sh)
    if xs >= xe or ys >= ye:
        return out
    a = alpha[ys - y0:ye - y0, xs - x0:xe - x0, None]
    roi = out[ys:ye, xs:xe].astype(np.float32)
    out[ys:ye, xs:xe] = (roi * (1 - a) + sprite[ys - y0:ye - y0, xs - x0:xe - x0] * a).astype(np.uint8)
    return out


@lru_cache(maxsize=1)
def _puffs():
    rng = np.random.default_rng(5)
    off = rng.normal(0, 1, (PUFFS, 2)) * (0.38, 0.32)
    return off, rng.uniform(0.09, 0.2, PUFFS), rng.uniform(0.8, 1.0, PUFFS)


@lru_cache(maxsize=2)
def _wisps(sh, sw):
    rng = np.random.default_rng(9)
    n = cv2.resize(rng.random((max(2, sh // 4), max(2, sw // 4))).astype(np.float32), (sw, sh), interpolation=cv2.INTER_CUBIC)
    return np.clip(cv2.GaussianBlur(n, (0, 0), 4) * 1.6 - 0.3, 0, 1)


def _opacity(t):
    if t < 0.2:
        return (t / 0.2) ** 0.7
    if t < 0.42:
        return 1.0
    return max(0.0, 1 - (t - 0.42) / 0.58) ** 1.6


def _smoke(out, t, cx, cy, bw, bh, core):
    """Nuvem desenhada em 1/4 da resolução e ampliada (fumaça é borrada mesmo)."""
    op = _opacity(t)
    if op <= 0:
        return out
    h, w = out.shape[:2]
    sw, sh = w // 4, h // 4
    dense = np.zeros((sh, sw), np.float32)   # onde tem fumaça
    light = np.zeros((sh, sw), np.float32)   # volume: claro em cima de cada bolota
    off, radius, shade = _puffs()
    grow = 1 - (1 - t) ** 2
    size = min(max(bw, bh * 0.6), 0.55 * w)
    for (dx, dy), r0, s in zip(off, radius, shade):
        px = (cx + dx * size * (1 + 0.8 * grow)) / 4
        py = (cy + dy * size * (1 + 0.6 * grow) - 0.08 * size * grow) / 4  # sobe um pouco
        r = max(2, int(r0 * size * (0.6 + 0.9 * grow) / 4))
        cv2.circle(dense, (int(px), int(py)), r, 1.0, -1)
        cv2.circle(light, (int(px - r * 0.25), int(py - r * 0.3)), max(1, int(r * 0.7)), float(s), -1)
    (kx, ky), (ka, kb) = core  # miolo denso sobre o tronco: esconde a troca
    cv2.ellipse(dense, (int(kx / 4), int(ky / 4)), (int(ka / 4), int(kb / 4)), 0, 0, 360, 1.0, -1)
    soft = max(3, int(size / 4 * 0.05)) * 2 + 1
    dense = cv2.GaussianBlur(dense, (soft, soft), 0)
    light = cv2.GaussianBlur(light, (soft * 2 + 1, soft * 2 + 1), 0)
    wisp = _wisps(sh, sw)
    alpha = np.clip(dense * (0.7 + 0.5 * wisp), 0, 1) * (0.95 * op)
    tone = 0.72 + 0.28 * np.clip(light / max(light.max(), 1e-3), 0, 1)  # sombra embaixo, luz em cima
    gray = tone * (0.9 + 0.1 * wisp)
    smoke = cv2.resize(cv2.merge([gray * 232, gray * 234, gray * 238]).astype(np.uint8), (w, h))
    alpha = cv2.resize(alpha, (w, h))
    return cv2.blendLinear(smoke, out, alpha, 1 - alpha)


def render(frame, mask, background, t):
    global _anchor
    if t <= 0:
        return frame
    h, w = mask.shape
    if _anchor is None:
        _anchor = _find_anchor(mask)
    ax, ab, ah, aw = _anchor
    cx, bottom, bh, bw = ax * w, ab * h, ah * h, aw * w

    k = float(np.clip((t - SWAP_START) / (SWAP_END - SWAP_START), 0, 1))
    k = k * k * (3 - 2 * k)  # suaviza o começo e o fim da troca
    lh = int(min(0.85 * h, max(0.3 * h, 0.7 * bh)))
    lw = max(8, int(lh * 0.42))
    base = min(h, bottom + 0.02 * h)
    out = frame.copy() if k <= 0 else blend(frame, fit_background(background, (h, w)), mask * k)
    if k > 0:
        sprite, alpha = _log(lh, lw)
        out = _paste(out, sprite, alpha * k, cx, base)
    core = ((cx, base - lh * 0.5), (lw * 1.1, lh * 0.62))
    return _smoke(out, t, cx, bottom - bh * 0.45, bw, bh, core)
