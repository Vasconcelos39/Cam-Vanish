import sys
import threading

import cv2
import pyvirtualcam


class CameraError(Exception):
    pass


def open_camera(index, width, height, fps):
    api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, api)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # sem isso o USB limita 720p a ~15 FPS
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        if cap.read()[0]:
            return cap
    cap.release()
    raise CameraError(f"Não consegui abrir a webcam {index}. Ela está conectada e livre? "
                      "Tente outro número com --camera 1.")


class ThreadedCamera:
    """Lê a webcam numa thread, pra esperar a câmera e processar o frame anterior ao mesmo tempo."""

    def __init__(self, cap):
        self._cap, self._frame, self._ok, self._new = cap, None, True, threading.Condition()
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self._running:
            ok, frame = self._cap.read()
            with self._new:
                self._ok, self._frame = ok, frame
                self._new.notify()
            if not ok:
                return

    def read(self):
        with self._new:
            if self._frame is None and self._ok:
                self._new.wait(timeout=2.0)
            ok, frame, self._frame = self._ok, self._frame, None
        return ok and frame is not None, frame

    def release(self):
        self._running = False
        self._cap.release()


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


HIDDEN_CAMERAS = ("obs virtual camera",)  # nossa própria saída: escolher ela filmaria a si mesma em loop


def list_cameras(names=None):
    """[(índice, nome)] das webcams, na ordem do DirectShow (a mesma do OpenCV)."""
    if names is None:
        try:
            from pygrabber.dshow_graph import FilterGraph
            names = FilterGraph().get_input_devices()
        except Exception:  # sem pygrabber ou fora do Windows: sem nomes, testa os primeiros índices
            names = [f"Camera {i}" for i in range(4)]
    return [(i, n) for i, n in enumerate(names) if not any(h in n.lower() for h in HIDDEN_CAMERAS)]
