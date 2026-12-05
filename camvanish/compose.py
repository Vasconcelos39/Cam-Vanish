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
    k = max(1, int(size[0] * near)) * 2 + 1
    person = (cv2.resize(mask, size, interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
    area = cv2.dilate(person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    extra = cv2.dilate(changed & area, np.ones((5, 5), np.uint8)).astype(np.float32)
    extra = cv2.resize(cv2.GaussianBlur(extra, (5, 5), 0), (w, h))
    return cv2.max(np.ascontiguousarray(mask, np.float32), extra)
