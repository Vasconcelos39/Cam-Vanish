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
    "blaze_face_short_range.tflite": _BASE + "face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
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
    """Confiança da IA → máscara sólida, maior que a pessoa, com beirada suave.

    Cobrir sobrando é invisível (fundo sobre fundo); cobrir faltando mostra a pessoa. Por isso:
    corte baixo, cresce na hora e só encolhe devagar (braço rápido não escapa).
    """

    def __init__(self, decay=0.8, grow=0.015, feather=0.01):
        self.decay, self.grow, self.feather = decay, grow, feather  # grow/feather = fração da largura
        self._prev = None

    def smooth(self, raw):
        solid = np.clip((raw.astype(np.float32, copy=False) - 0.2) / 0.2, 0, 1)
        if self._prev is not None and self._prev.shape == solid.shape:
            solid = np.maximum(solid, self._prev * self.decay)
        self._prev = solid
        w = solid.shape[1]
        g = max(1, int(w * self.grow)) * 2 + 1
        m = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g)))  # cobre a borda
        f = max(1, int(w * self.feather)) * 2 + 1
        return cv2.GaussianBlur(m, (f, f), 0)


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


class FaceDetector:
    def __init__(self, model):
        self._det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO))
        self._last, self._last_ts = None, -10**9
        self.fresh = False  # True se o rosto foi visto neste frame (False = usando a memória)

    def forehead(self, frame_bgr, ts_ms, memory_ms=1500):
        """(x, y, largura do rosto) da testa, normalizados; None sem rosto.

        A mão na testa costuma tapar o rosto: por isso lembra a última testa vista por `memory_ms`.
        """
        found = self._det.detect_for_video(_mp_image(frame_bgr), ts_ms).detections
        self.fresh = bool(found)
        if not found:
            return self._last if ts_ms - self._last_ts <= memory_ms else None
        h, w = frame_bgr.shape[:2]
        box = max(found, key=lambda d: d.bounding_box.width).bounding_box
        eyes = max(found, key=lambda d: d.bounding_box.width).keypoints[:2]  # olho direito, olho esquerdo
        ex, ey = (eyes[0].x + eyes[1].x) / 2, (eyes[0].y + eyes[1].y) / 2
        fw = box.width / w
        self._last, self._last_ts = (ex, ey - 0.42 * box.height / h, fw), ts_ms  # meio da testa, acima das sobrancelhas
        return self._last

    def close(self):
        self._det.close()
