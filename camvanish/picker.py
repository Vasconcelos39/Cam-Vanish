"""Tela de escolha da câmera: prévia ao vivo de cada uma, clique/setas/número, lembra a última usada."""
import cv2
import numpy as np

from . import ui
from .output import CameraError, open_camera

WINDOW = "Cam Vanish"
TILE_W, TILE_H = 480, 270
MARGIN, HEADER, LABEL, FOOTER = 28, 96, 44, 56
BG = (30, 26, 24)  # fundo escuro (BGR)
CARD = (48, 42, 40)
ACCENT = (255, 190, 70)  # azul claro de destaque (BGR)
MUTED = (170, 165, 160)
KEY_LEFT, KEY_RIGHT = (2424832, 65361, 81), (2555904, 65363, 83)  # setas no Windows / Linux


def _layout(n, tile_w=TILE_W, tile_h=TILE_H, label=LABEL):
    cols = 1 if n == 1 else 2 if n <= 4 else 3
    rows = -(-n // cols)
    w = cols * tile_w + (cols + 1) * MARGIN
    h = HEADER + rows * (tile_h + label + MARGIN) + FOOTER
    boxes = []
    for i in range(n):
        r, c = divmod(i, cols)
        x = MARGIN + c * (tile_w + MARGIN)
        y = HEADER + r * (tile_h + label + MARGIN)
        boxes.append((x, y, x + tile_w, y + tile_h + label))
    return w, h, boxes


def _hit(boxes, x, y):
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        if x0 <= x < x1 and y0 <= y < y1:
            return i
    return None


def _draw(opened, frames, boxes, size, selected):
    w, h = size
    canvas = np.empty((h, w, 3), np.uint8)
    canvas[:] = BG
    ui.text(canvas, "Escolha a câmera", (MARGIN, 26), 30, bold=True, shadow=False)
    ui.text(canvas, "A OBS Virtual Camera não aparece aqui: ela é a saída do próprio app.", (MARGIN, 66),
            15, MUTED, shadow=False)
    for i, ((_, name, _), frame, (x0, y0, x1, y1)) in enumerate(zip(opened, frames, boxes)):
        sel = i == selected
        cv2.rectangle(canvas, (x0 - 4, y0 - 4), (x1 + 3, y1 + 3), ACCENT if sel else CARD, -1 if sel else 2)
        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), CARD, -1)
        if frame is None:
            ui.text(canvas, "sem imagem", ((x0 + x1) // 2, y0 + TILE_H // 2), 18, MUTED, anchor="mm", shadow=False)
        else:
            canvas[y0:y0 + TILE_H, x0:x1] = cv2.resize(frame, (TILE_W, TILE_H))
        badge = (x0 + 22, y0 + TILE_H + LABEL // 2)
        cv2.circle(canvas, badge, 13, ACCENT if sel else MUTED, -1, cv2.LINE_AA)
        ui.text(canvas, str(i + 1), badge, 16, BG, bold=True, anchor="mm", shadow=False)
        label = name if len(name) <= 40 else name[:39] + "…"
        ui.text(canvas, label, (x0 + 44, badge[1]), 18, (255, 255, 255) if sel else MUTED, bold=sel,
                anchor="lm", shadow=False)
    hint = "Clique na câmera  ·  ← → e Enter  ·  ou aperte o número  ·  Esc sai"
    ui.text(canvas, hint, (w // 2, h - FOOTER // 2), 16, MUTED, anchor="mm", shadow=False)
    return canvas


def choose_camera(cameras, preferred=None):
    """cameras = [(índice, nome)]; preferred = nome da última usada. Devolve (índice, nome) ou None."""
    opened = []
    for index, name in cameras:
        try:
            opened.append((index, name, open_camera(index, 640, 360, 30)))
        except CameraError:
            pass  # câmera listada mas ocupada/desligada: nem mostra
    if len(opened) <= 1:
        for _, _, cap in opened:
            cap.release()
        return opened[0][:2] if opened else None

    names = [name for _, name, _ in opened]
    selected = names.index(preferred) if preferred in names else 0
    w, h, boxes = _layout(len(opened))
    state = {"hover": None, "click": None}

    def on_mouse(event, x, y, *_):
        i = _hit(boxes, x, y)
        if event == cv2.EVENT_MOUSEMOVE:
            state["hover"] = i
        elif event == cv2.EVENT_LBUTTONUP and i is not None:
            state["click"] = i

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            frames = []
            for _, _, cap in opened:
                ok, f = cap.read()
                frames.append(f if ok and f.mean() > 2 else None)  # quase preto = câmera sem imagem
            if state["hover"] is not None:
                selected = state["hover"]
            cv2.imshow(WINDOW, _draw(opened, frames, boxes, (w, h), selected))
            if state["click"] is not None:
                return opened[state["click"]][:2]
            key = cv2.waitKeyEx(30)
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key in (13, 10, 32):
                return opened[selected][:2]
            if key in KEY_LEFT:
                selected = (selected - 1) % len(opened)
            elif key in KEY_RIGHT:
                selected = (selected + 1) % len(opened)
            elif ord("1") <= key < ord("1") + len(opened):
                return opened[key - ord("1")][:2]
    finally:
        for _, _, cap in opened:
            cap.release()
        cv2.destroyWindow(WINDOW)  # o preview recria a janela redimensionável


EFFECT_W, EFFECT_H = 320, 150
EFFECT_COLORS = {"vanish": (200, 200, 90), "particles": (120, 170, 210), "naruto": (40, 140, 245),
                 "goku": (60, 200, 250), "itachi": (60, 50, 220)}  # faixa colorida de cada cartão (BGR)


def _wrap(s, limit=34):
    lines, cur = [], ""
    for word in s.split():
        if cur and len(cur) + 1 + len(word) > limit:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    return lines + [cur]


def _draw_effects(effects, boxes, size, selected):
    w, h = size
    canvas = np.empty((h, w, 3), np.uint8)
    canvas[:] = BG
    ui.text(canvas, "Escolha o efeito", (MARGIN, 26), 30, bold=True, shadow=False)
    ui.text(canvas, "Dá pra trocar depois com as teclas 1 a 5 (ou M). Pra voltar de qualquer efeito: faça V.",
            (MARGIN, 66), 15, MUTED, shadow=False)
    for i, ((key, name, hint), (x0, y0, x1, y1)) in enumerate(zip(effects, boxes)):
        sel = i == selected
        cv2.rectangle(canvas, (x0 - 4, y0 - 4), (x1 + 3, y1 + 3), ACCENT if sel else CARD, -1 if sel else 2)
        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), CARD, -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + 8, y1 - 1), EFFECT_COLORS.get(key, MUTED), -1)
        badge = (x0 + 38, y0 + 36)
        cv2.circle(canvas, badge, 15, ACCENT if sel else MUTED, -1, cv2.LINE_AA)
        ui.text(canvas, str(i + 1), badge, 17, BG, bold=True, anchor="mm", shadow=False)
        ui.text(canvas, name, (x0 + 64, badge[1]), 26, (255, 255, 255) if sel else (225, 220, 215), bold=True,
                anchor="lm", shadow=False)
        for k, line in enumerate(_wrap(hint)):
            ui.text(canvas, line, (x0 + 24, y0 + 80 + 26 * k), 17, (235, 230, 225) if sel else MUTED, shadow=False)
    hint = "Clique no efeito  ·  ← → e Enter  ·  ou aperte o número  ·  Esc sai"
    ui.text(canvas, hint, (w // 2, h - FOOTER // 2), 16, MUTED, anchor="mm", shadow=False)
    return canvas


def choose_effect(effects, current=None):
    """effects = [(chave, nome, dica do gesto)]. Devolve a chave escolhida ou None (Esc)."""
    keys = [k for k, _, _ in effects]
    selected = keys.index(current) if current in keys else 0
    w, h, boxes = _layout(len(effects), EFFECT_W, EFFECT_H, 0)
    state = {"hover": None, "click": None}

    def on_mouse(event, x, y, *_):
        i = _hit(boxes, x, y)
        if event == cv2.EVENT_MOUSEMOVE:
            state["hover"] = i
        elif event == cv2.EVENT_LBUTTONUP and i is not None:
            state["click"] = i

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            if state["hover"] is not None:
                selected = state["hover"]
            cv2.imshow(WINDOW, _draw_effects(effects, boxes, (w, h), selected))
            if state["click"] is not None:
                return keys[state["click"]]
            key = cv2.waitKeyEx(30)
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key in (13, 10, 32):
                return keys[selected]
            if key in KEY_LEFT:
                selected = (selected - 1) % len(keys)
            elif key in KEY_RIGHT:
                selected = (selected + 1) % len(keys)
            elif ord("1") <= key < ord("1") + len(keys):
                return keys[key - ord("1")]
    finally:
        cv2.destroyWindow(WINDOW)
