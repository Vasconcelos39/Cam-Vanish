"""Texto bonito (fonte do Windows, com acento) desenhado em cima de imagens do OpenCV."""
import json
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # sem Pillow: cai no texto simples do OpenCV
    Image = None

_FONTS = {True: ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"],
          False: ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]}


@lru_cache(maxsize=32)
def _font(size, bold):
    if Image is None:
        return None
    for path in _FONTS[bold]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return None


@lru_cache(maxsize=256)
def _glyphs(s, size, bold):
    """Máscara (0..1) do texto já desenhado; cache porque os mesmos textos se repetem todo frame."""
    font = _font(size, bold)
    l, t, r, b = font.getbbox(s)
    pad = max(2, size // 10)
    tile = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), 0)
    ImageDraw.Draw(tile).text((pad - l, pad - t), s, font=font, fill=255)
    a = np.asarray(tile, np.float32) / 255
    shadow = cv2.GaussianBlur(cv2.dilate(a, np.ones((3, 3), np.uint8)), (0, 0), max(1, size / 18))
    return a, np.clip(shadow * 1.4, 0, 1)


def text(img, s, xy, size=24, color=(255, 255, 255), bold=False, anchor="lt", shadow=True):
    """Desenha `s` em img (BGR). anchor: l/m/r na horizontal + t/m/b na vertical. Devolve (largura, altura)."""
    if not s:
        return 0, 0
    if _font(size, bold) is None:
        ascii_s = s.encode("ascii", "ignore").decode()
        cv2.putText(img, ascii_s, (int(xy[0]), int(xy[1]) + size), cv2.FONT_HERSHEY_SIMPLEX,
                    size / 32, color, 2 if bold else 1, cv2.LINE_AA)
        return len(ascii_s) * size // 2, size
    a, sh = _glyphs(s, size, bold)
    h, w = a.shape
    x, y = int(xy[0]), int(xy[1])
    x -= {"l": 0, "m": w // 2, "r": w}[anchor[0]]
    y -= {"t": 0, "m": h // 2, "b": h}[anchor[1]]
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x0 >= x1 or y0 >= y1:
        return w, h
    roi = img[y0:y1, x0:x1].astype(np.float32)
    a = a[y0 - y:y1 - y, x0 - x:x1 - x, None]
    if shadow:
        roi *= 1 - 0.75 * sh[y0 - y:y1 - y, x0 - x:x1 - x, None]
    roi += (np.array(color, np.float32) - roi) * a
    img[y0:y1, x0:x1] = roi.astype(np.uint8)
    return w, h


def _config_path():
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "CamVanish" / "config.json"


def load_config():
    try:
        return json.loads(_config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_config(**values):
    cfg = load_config()
    cfg.update(values)
    try:
        path = _config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass  # sem lugar pra salvar: só não lembra da próxima vez
