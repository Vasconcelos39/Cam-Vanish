import sys

import cv2
import pyvirtualcam


class CameraError(Exception):
    pass


def open_camera(index, width, height, fps):
    api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, api)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        if cap.read()[0]:
            return cap
    cap.release()
    raise CameraError(f"Não consegui abrir a webcam {index}. Ela está conectada e livre? "
                      "Tente outro número com --camera 1.")


class VirtualOutput:
    def __init__(self, width, height, fps, factory=pyvirtualcam.Camera):
        self.width, self.height = width, height
        self.device = None
        try:
            self._cam = factory(width=width, height=height, fps=fps, backend="obs")
            self.device = self._cam.device
        except Exception as e:
            self._cam = None
            print(f"Aviso: câmera virtual indisponível ({e}). Seguindo só com o preview.")

    @property
    def active(self):
        return self._cam is not None

    def send(self, frame_bgr):
        if not self._cam:
            return
        if frame_bgr.shape[:2] != (self.height, self.width):
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))
        self._cam.send(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    def close(self):
        if self._cam:
            self._cam.close()
