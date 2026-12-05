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
