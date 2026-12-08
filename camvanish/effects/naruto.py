"""Jutsu da substituição: nuvem de fumaça e, quando ela se desfaz, sobrou um tronco no lugar."""
from functools import lru_cache

import cv2
import numpy as np

from ..compose import blend, fit_background
from ..gesture import palms_together

NAME = "Naruto"
HINT = "Junte as palmas na frente do corpo"
DURATION = 2.0
GESTURE = palms_together
SOUND = "poof"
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


_BARK = (38, 82, 135)  # marrom da casca (BGR)
_BARK_DARK = (24, 52, 92)  # sombra chapada (cel shading)
_BARK_LIGHT = (70, 125, 188)  # faixa de luz
_LINE = (18, 32, 52)  # riscos da casca
_CUT = (150, 198, 232)  # madeira clara do corte
_RING = (100, 150, 196)
_OUTLINE = (20, 20, 25)


@lru_cache(maxsize=4)
def _log(hh, ww):
    """Tronco estilo anime (contorno preto + sombra em faixas): (cor BGR float32, alpha float32)."""
    S = 2  # desenha em dobro e reduz no fim: borda lisa
    rng = np.random.default_rng(3)
    W, H = ww * S, hh * S
    cap = max(4, int(W * 0.34))  # altura da elipse da tampa
    stub = int(W * 0.42)  # comprimento do toco de galho
    px, py = stub + 6 * S, 6 * S  # margem pro toco, pro contorno e pra girar
    CW, CH = W + 2 * px, H + cap + 2 * py
    left, right, top_y, bot_y = px, px + W, py + cap // 2, py + H
    cxl = px + W // 2
    alpha = np.zeros((CH, CW), np.uint8)
    color = np.zeros((CH, CW, 3), np.uint8)

    def body(img, value):
        cv2.rectangle(img, (left, top_y), (right, bot_y), value, -1)
        cv2.ellipse(img, (cxl, bot_y), (W // 2, cap // 2), 0, 0, 180, value, -1)
        cv2.ellipse(img, (cxl, top_y), (W // 2, cap // 2), 0, 0, 360, value, -1)

    # toco de galho saindo pela direita, um pouco pra cima
    sy = top_y + int(H * 0.38)
    stub_poly = np.array([(right - 4 * S, sy - int(W * 0.09)), (right + stub, sy - int(W * 0.2)),
                          (right + stub, sy - int(W * 0.04)), (right - 4 * S, sy + int(W * 0.09))], np.int32)
    stub_end = (right + stub, sy - int(W * 0.12))
    stub_axes = (max(2, int(W * 0.05)), max(3, int(W * 0.085)))
    for img, v in ((alpha, 255), (color, _BARK)):
        body(img, v)
        cv2.fillPoly(img, [stub_poly], v)
        cv2.ellipse(img, stub_end, stub_axes, 0, 0, 360, v, -1)

    # sombra e luz chapadas (faixas verticais), recortadas pelo formato do tronco
    bands = np.zeros_like(color)
    bands[:] = _BARK
    cv2.rectangle(bands, (0, 0), (left + int(W * 0.3), CH), _BARK_DARK, -1)
    cv2.rectangle(bands, (left + int(W * 0.62), 0), (left + int(W * 0.74), CH), _BARK_LIGHT, -1)
    inside = cv2.inRange(color, _BARK, _BARK)  # só o corpo e o toco
    color[inside > 0] = bands[inside > 0]

    # riscos da casca: traços ondulados verticais
    for _ in range(9):
        x = left + int(rng.uniform(0.08, 0.92) * W)
        y0 = top_y + cap // 2 + int(rng.uniform(0.02, 0.5) * H)
        y1 = min(bot_y - S, y0 + int(rng.uniform(0.15, 0.4) * H))
        ys = np.linspace(y0, y1, 8)
        xs = x + np.sin(np.linspace(0, rng.uniform(2, 5), 8)) * W * 0.02
        cv2.polylines(color, [np.stack([xs, ys], 1).astype(np.int32)], False, _LINE, 2 * S, cv2.LINE_AA)

    # nó na madeira
    knot = (left + int(W * 0.38), top_y + int(H * 0.6))
    cv2.ellipse(color, knot, (int(W * 0.08), int(W * 0.06)), 0, 0, 360, _LINE, -1)
    cv2.ellipse(color, knot, (int(W * 0.045), int(W * 0.03)), 0, 0, 360, _BARK_DARK, -1)

    # tampa cortada: aro de casca, madeira clara, anéis e miolo
    cv2.ellipse(color, (cxl, top_y), (W // 2, cap // 2), 0, 0, 360, _BARK_DARK, -1)
    cv2.ellipse(color, (cxl, top_y), (int(W * 0.44), int(cap * 0.42)), 0, 0, 360, _CUT, -1)
    for k in (0.32, 0.2, 0.09):
        cv2.ellipse(color, (cxl, top_y), (int(W * k), max(1, int(cap * k * 0.95))), 0, 0, 360, _RING, S, cv2.LINE_AA)
    cv2.ellipse(color, stub_end, stub_axes, 0, 0, 360, _CUT, -1)  # corte do toco
    cv2.ellipse(color, stub_end, (stub_axes[0] // 2, stub_axes[1] // 2), 0, 0, 360, _RING, S)

    # contorno preto de anime: em volta de tudo + linha da tampa
    contours, _ = cv2.findContours(alpha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(color, contours, -1, _OUTLINE, 3 * S, cv2.LINE_AA)
    cv2.drawContours(alpha, contours, -1, 255, 3 * S, cv2.LINE_AA)
    cv2.ellipse(color, (cxl, top_y), (W // 2, cap // 2), 0, 0, 360, _OUTLINE, 2 * S, cv2.LINE_AA)
    cv2.ellipse(color, (cxl, top_y), (int(W * 0.44), int(cap * 0.42)), 0, 0, 360, _OUTLINE, S, cv2.LINE_AA)
    cv2.ellipse(color, stub_end, stub_axes, 0, 0, 360, _OUTLINE, S, cv2.LINE_AA)

    # leve inclinação e redução pro tamanho final
    rot = cv2.getRotationMatrix2D((CW / 2, bot_y), 8, 1.0)
    color = cv2.warpAffine(color, rot, (CW, CH), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpAffine(alpha, rot, (CW, CH), flags=cv2.INTER_LINEAR)
    size = (CW // S, CH // S)
    color = cv2.resize(color, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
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
    lw = max(8, int(lh * 0.5))
    base = min(h, bottom + 0.02 * h)
    out = frame.copy() if k <= 0 else blend(frame, fit_background(background, (h, w)), mask * k)
    if k > 0:
        sprite, alpha = _log(lh, lw)
        out = _paste(out, sprite, alpha * k, cx, base)
    core = ((cx, base - lh * 0.5), (lw * 1.1, lh * 0.62))
    return _smoke(out, t, cx, bottom - bh * 0.45, bw, bh, core)
