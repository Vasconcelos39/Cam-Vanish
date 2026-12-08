"""Coisas desenhadas só no preview (nunca vão pra câmera virtual)."""
import cv2
import numpy as np

from . import ui

ACCENT = (255, 190, 70)
GREEN, RED, GRAY = (90, 200, 90), (70, 70, 230), (150, 150, 150)


def gesture_ring(img, center, progress):
    """Anel que enche enquanto você segura o gesto; center normalizado (0..1)."""
    if progress <= 0 or center is None:
        return
    h, w = img.shape[:2]
    c = (int(center[0] * w), int(center[1] * h))
    r = max(18, h // 18)
    cv2.circle(img, c, r, (40, 40, 40), max(4, r // 5), cv2.LINE_AA)
    cv2.ellipse(img, c, (r, r), -90, 0, 360 * min(1.0, progress), GREEN if progress >= 1 else ACCENT,
                max(4, r // 5), cv2.LINE_AA)


def hands_center(hands):
    pts = [p for hand in hands[:2] for p in hand]
    if not pts:
        return None
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def status_dot(img, vcam_active):
    """Bolinha no canto: câmera virtual mandando imagem (verde) ou não (vermelha)."""
    h, w = img.shape[:2]
    size = max(14, h // 48)
    label = "Câmera virtual" if vcam_active else "Sem câmera virtual"
    x, y = w - size, size + 4
    ui.text(img, label, (x - size - 8, y), size, (255, 255, 255), anchor="rm")
    cv2.circle(img, (x - size // 2, y), size // 2, GREEN if vcam_active else RED, -1, cv2.LINE_AA)


def help_panel(img, effects, current, keys):
    """Painel da tecla H: gesto de cada efeito e as teclas."""
    h, w = img.shape[:2]
    pw, ph = min(w - 40, 620), min(h - 40, 120 + 30 * (len(effects) + len(keys)))
    x0, y0 = (w - pw) // 2, (h - ph) // 2
    roi = img[y0:y0 + ph, x0:x0 + pw]
    roi[:] = (roi * 0.25).astype(np.uint8)  # escurece atrás do painel
    s = max(14, min(20, ph // 26))
    y = y0 + 20
    ui.text(img, "Gestos", (x0 + 24, y), s + 6, bold=True)
    y += int(s * 2.2)
    for n, (key, name, hint) in enumerate(effects, 1):
        color = ACCENT if key == current else (235, 235, 235)
        ui.text(img, f"{n}  {name}", (x0 + 24, y), s, color, bold=True)
        ui.text(img, hint, (x0 + 190, y), s, color)
        y += int(s * 1.5)
    ui.text(img, "Pra voltar de qualquer efeito: faça V", (x0 + 24, y), s, GRAY)
    y += int(s * 2.2)
    ui.text(img, "Teclas", (x0 + 24, y), s + 6, bold=True)
    y += int(s * 2.2)
    for k, what in keys:
        ui.text(img, k, (x0 + 24, y), s, (235, 235, 235), bold=True)
        ui.text(img, what, (x0 + 190, y), s, (235, 235, 235))
        y += int(s * 1.5)
