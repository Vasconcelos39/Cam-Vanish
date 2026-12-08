from functools import lru_cache

import cv2
import numpy as np


def fit_background(background, shape):
    h, w = shape
    if background.shape[:2] == (h, w):
        return background
    return cv2.resize(background, (w, h))


def blend(frame, background, alpha):
    alpha = np.ascontiguousarray(alpha, np.float32)
    return cv2.blendLinear(background, frame, alpha, 1 - alpha)


def exposure_gain(frame, background, mask, prev=None, smooth=0.2):
    """Ganho por canal que deixa o fundo guardado com o brilho/cor do frame ao vivo.

    Mede só onde a pessoa não está; a webcam reajusta exposição quando alguém entra na frente.
    """
    h, w = mask.shape
    size = (max(1, w // 8), max(1, h // 8))
    f = cv2.resize(frame, size, interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
    b = cv2.resize(background, size, interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
    free = cv2.resize(mask, size, interpolation=cv2.INTER_AREA).reshape(-1) < 0.05
    if free.sum() < 20:  # pessoa cobrindo tudo: mantém o último ganho
        return prev if prev is not None else np.ones(3, np.float32)
    gain = np.clip(f[free].mean(0) / np.maximum(b[free].mean(0), 1), 0.5, 2.0)
    return gain if prev is None else prev + (gain - prev) * smooth  # suaviza pra não piscar


def apply_gain(background, gain):
    return cv2.multiply(background, (float(gain[0]), float(gain[1]), float(gain[2]), 0.0))


def expand_with_difference(frame, background, mask, near=0.12, thresh=30):
    """Soma à máscara o que difere do fundo perto da pessoa: objeto na mão, braço borrado, sombra.

    A IA só enxerga "pessoa"; o fundo guardado enxerga qualquer coisa que não estava lá.
    `near` (fração da largura) limita a busca ao redor da pessoa pra luz/ruído longe não entrar.
    """
    h, w = mask.shape
    small = lambda img: np.ascontiguousarray(img[::4, ::4])  # amostragem simples: barato e o OPEN limpa o ruído
    diff = cv2.absdiff(small(frame), small(background)).max(axis=2)
    size = (diff.shape[1], diff.shape[0])
    changed = cv2.morphologyEx((diff > thresh).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    person = (cv2.resize(mask, size, interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
    # perto da pessoa = distância até ela < near × largura (distância é bem mais rápida que dilatar com pincel enorme)
    area = (cv2.distanceTransform(1 - person, cv2.DIST_L2, 3) < size[0] * near).astype(np.uint8)
    extra = cv2.dilate(changed & area, np.ones((5, 5), np.uint8)).astype(np.float32)
    extra = cv2.resize(cv2.GaussianBlur(extra, (5, 5), 0), (w, h))
    return cv2.max(np.ascontiguousarray(mask, np.float32), extra)


def noise_level(frame, mask):
    """Quanto chiado (desvio padrão, em níveis 0-255) a câmera tem, medido onde a pessoa não está."""
    gray = cv2.cvtColor(np.ascontiguousarray(frame[::2, ::2]), cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 1.0)  # tira a imagem e sobra o chiado (e bordas)
    free = mask[::2, ::2] < 0.05
    if free.sum() < 500:
        return None
    d = np.abs(detail[free])
    return float(np.median(d) * 1.48 * 1.3)  # mediana ignora bordas fortes; 1.48 = MAD→desvio; 1.3 = calibrado na câmera real


GRAIN_TILE = 256


@lru_cache(maxsize=1)
def _grain_bank(n=4):
    rng = np.random.default_rng(31)
    return [np.clip(rng.normal(0, 32, (GRAIN_TILE, GRAIN_TILE, 3)), -127, 127).astype(np.int8) for _ in range(n)]


def add_grain(background, mask, sigma, seed):
    """Põe chiado novo (a cada frame) no fundo onde ele vai aparecer, pra não ficar um 'buraco liso'."""
    if not sigma or sigma < 0.5:
        return background
    rows = np.flatnonzero(mask.max(axis=1) > 0.02)
    cols = np.flatnonzero(mask.max(axis=0) > 0.02)
    if not len(rows):
        return background
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    bank = _grain_bank()
    tile = bank[seed % len(bank)]
    dy, dx = (seed * 7919) % GRAIN_TILE, (seed * 104729) % GRAIN_TILE  # desloca o padrão pra não repetir
    reps = (-(-(y1 - y0 + dy) // GRAIN_TILE), -(-(x1 - x0 + dx) // GRAIN_TILE), 1)
    noise = np.tile(tile, reps)[dy:dy + y1 - y0, dx:dx + x1 - x0].astype(np.float32) * (sigma / 32)
    out = background.copy()
    out[y0:y1, x0:x1] = np.clip(out[y0:y1, x0:x1] + noise, 0, 255).astype(np.uint8)
    return out
