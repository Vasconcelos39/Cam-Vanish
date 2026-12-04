import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

_BASE = "https://storage.googleapis.com/mediapipe-models/"
MODELS = {
    "selfie_segmenter.tflite": _BASE + "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
    "hand_landmarker.task": _BASE + "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
}


def ensure_models(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, url in MODELS.items():
        path = folder / name
        if not path.exists():
            print(f"Baixando modelo {name}...")
            part = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(url, part)
            part.replace(path)
        paths[name] = path
    return paths


def _mp_image(frame_bgr):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


class MaskSmoother:
    """Confiança da IA → máscara sólida, um pouco maior que a pessoa, com beirada suave."""

    def __init__(self, alpha=0.6, grow=0.015, feather=0.01):
        self.alpha, self.grow, self.feather = alpha, grow, feather  # grow/feather = fração da largura
        self._prev = None

    def smooth(self, raw):
        m = raw.astype(np.float32, copy=False)
        if self._prev is not None and self._prev.shape == m.shape:
            m = cv2.addWeighted(m, self.alpha, self._prev, 1 - self.alpha, 0)
        self._prev = m
        # confiança 0,35–0,55 vira 0→1: dentro do corpo fica 1 sólido (sem fantasma transparente)
        solid = np.clip((m - 0.35) / 0.2, 0, 1)
        w = m.shape[1]
        g = max(1, int(w * self.grow)) * 2 + 1
        solid = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g)))  # cobre a borda e o atraso
        f = max(1, int(w * self.feather)) * 2 + 1
        return cv2.GaussianBlur(solid, (f, f), 0)


class Segmenter:
    def __init__(self, model):
        self._seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True, output_category_mask=False))

    def mask(self, frame_bgr, ts_ms):
        masks = self._seg.segment_for_video(_mp_image(frame_bgr), ts_ms).confidence_masks
        return masks[-1].numpy_view().astype(np.float32).reshape(frame_bgr.shape[:2])  # último canal = pessoa

    def close(self):
        self._seg.close()


class HandDetector:
    def __init__(self, model, max_hands=2):
        self._det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO, num_hands=max_hands))

    def hands(self, frame_bgr, ts_ms):
        res = self._det.detect_for_video(_mp_image(frame_bgr), ts_ms)
        return [[(p.x, p.y) for p in hand] for hand in res.hand_landmarks]

    def close(self):
        self._det.close()
