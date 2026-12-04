import cv2
import numpy as np


def fit_background(background, shape):
    h, w = shape
    if background.shape[:2] == (h, w):
        return background
    return cv2.resize(background, (w, h))


def blend(frame, background, alpha):
    a = alpha[..., None]
    return (frame * (1 - a) + background * a + 0.5).astype(np.uint8)
