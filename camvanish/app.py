import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .controller import Controller
from .effects import ORDER
from .gesture import GestureTrigger
from .output import CameraError, ThreadedCamera, VirtualOutput, open_camera
from .vision import HandDetector, MaskSmoother, Segmenter, ensure_models

WINDOW = "Cam Vanish"
COUNTDOWN = 3.0
BG_FRAMES = 10
ANALYSIS_W = 640
NAMES = {"vanish": "Vanish", "particles": "Particulas"}  # putText não desenha acento


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="camvanish", description="Suma da webcam fazendo V com os dedos.")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--mode", choices=ORDER, default="vanish")
    p.add_argument("--no-virtual", action="store_true", help="não abre a câmera virtual do OBS")
    return p.parse_args(argv)


def _text(img, text, big=False):
    scale, thick = (3.0, 6) if big else (0.9, 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    org = ((img.shape[1] - tw) // 2, (img.shape[0] + th) // 2 if big else img.shape[0] - 30)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)


def main(argv=None):
    args = parse_args(argv)
    try:
        cap = ThreadedCamera(open_camera(args.camera, args.width, args.height, args.fps))
    except CameraError as e:
        print(e)
        return 1

    models = ensure_models(Path(__file__).resolve().parent.parent / "models")
    seg = Segmenter(models["selfie_segmenter.tflite"])
    hands = HandDetector(models["hand_landmarker.task"])
    smoother, gesture, ctrl = MaskSmoother(), GestureTrigger(), Controller(args.mode)
    vcam = None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    countdown_end = time.monotonic() + COUNTDOWN  # primeira captura de fundo é automática
    grabbed = []
    msg, msg_end = "Saia da frente da camera", countdown_end
    last_ts, fullscreen = 0, False

    def say(text, secs=2.0):
        nonlocal msg, msg_end
        msg, msg_end = text, time.monotonic() + secs

    def trigger(now):
        if not ctrl.trigger(now):
            say("Aperte ESPACO para capturar o fundo")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("A webcam parou de mandar imagem.")
                break
            if vcam is None and not args.no_virtual:
                vcam = VirtualOutput(frame.shape[1], frame.shape[0], args.fps)
                if vcam.active:
                    print(f"Câmera virtual ativa: {vcam.device}")

            now = time.monotonic()
            last_ts = ts = max(int(now * 1000), last_ts + 1)
            # IA roda numa cópia pequena (o modelo reduz pra 256 px por dentro de qualquer jeito)
            small = cv2.resize(frame, (ANALYSIS_W, ANALYSIS_W * frame.shape[0] // frame.shape[1]))
            mask = cv2.resize(smoother.smooth(seg.mask(small, ts)), (frame.shape[1], frame.shape[0]))
            capturing = countdown_end is not None

            if capturing and now >= countdown_end:
                grabbed.append(frame.astype(np.float32))
                if len(grabbed) >= BG_FRAMES:
                    ctrl.set_background((sum(grabbed) / len(grabbed)).astype(np.uint8))
                    grabbed, countdown_end = [], None
                    say("Fundo capturado! Faca V com os dedos")
            elif not capturing and gesture.feed(hands.hands(small, ts), now):
                trigger(now)

            out = ctrl.render(frame, mask, now)
            if vcam:
                vcam.send(out)

            preview = out.copy()
            if countdown_end is not None and now < countdown_end:
                _text(preview, str(int(countdown_end - now) + 1), big=True)
            if now < msg_end:
                _text(preview, msg)
            cv2.imshow(WINDOW, preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                countdown_end, grabbed = now + COUNTDOWN, []
                say("Saia da frente da camera", COUNTDOWN)
            elif key == ord("v"):
                trigger(now)
            elif key == ord("r"):
                ctrl.reset(now)
            elif key == ord("m"):
                say(f"Efeito: {NAMES[ctrl.next_effect()]}", 1.5)
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
    finally:
        cap.release()
        seg.close()
        hands.close()
        if vcam:
            vcam.close()
        cv2.destroyAllWindows()
    return 0
