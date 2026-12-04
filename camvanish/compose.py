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
