import argparse
import json
import time
import unicodedata

import cv2
import numpy as np

from .controller import Controller
from .effects import EFFECTS, ORDER
from .gesture import FOREHEAD_RADIUS, GestureTrigger, describe
from . import sound, ui
from .output import CameraError, ThreadedCamera, VirtualOutput, list_cameras, open_camera
from .paths import app_dir, models_dir
from .picker import choose_camera
from .vision import FaceDetector, HandDetector, MaskSmoother, Segmenter, ensure_models

WINDOW = "Cam Vanish"
COUNTDOWN = 3.0
BG_FRAMES = 10
ANALYSIS_W = 640
NAMES = {"vanish": "Vanish", "particles": "Partículas", "naruto": "Naruto", "goku": "Goku", "itachi": "Itachi"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="camvanish", description="Suma da webcam fazendo V com os dedos.")
    p.add_argument("--camera", type=int, default=None, help="pula a tela de escolha")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--mode", choices=ORDER, default="vanish")
    p.add_argument("--goku-hold", type=float, default=None,
                   help="segundos com os dedos na testa (padrão 1; também muda com + e - no modo Goku)")
    p.add_argument("--mute", action="store_true", help="sem sons")
    p.add_argument("--no-virtual", action="store_true", help="não abre a câmera virtual do OBS")
    p.add_argument("--debug", action="store_true", help="mostra o que a IA vê e grava em debug/gestos-*.jsonl")
    return p.parse_args(argv)


def _text(img, text, big=False):
    h, w = img.shape[:2]
    if big:
        ui.text(img, text, (w // 2, h // 2), max(60, h // 5), bold=True, anchor="mm")
    else:
        ui.text(img, text, (w // 2, h - max(24, h // 24)), max(20, h // 26), bold=True, anchor="mb")


def _draw_debug(img, found, face, info):
    """Modo --debug: pontos das mãos, círculo da testa (o raio é a distância que conta) e as medidas."""
    h, w = img.shape[:2]
    for hand in found:
        for x, y in hand:
            cv2.circle(img, (int(x * w), int(y * h)), 3, (0, 255, 0), -1)
    if face:
        cv2.circle(img, (int(face[0] * w), int(face[1] * h)), int(FOREHEAD_RADIUS * face[2] * w), (0, 200, 255), 2)
    lines = [f"maos: {info['maos']}  testa: {'sim' if face else 'nao'}"]
    lines += [f"{k}: " + " ".join(f"{n}={v}" for n, v in m.items()) for k, m in info.items() if k in ("m0", "m1")]
    cv2.rectangle(img, (0, 0), (w, 12 + 24 * len(lines)), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (10, 28 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def main(argv=None):
    args = parse_args(argv)
    if args.camera is None:
        chosen = choose_camera(list_cameras(), preferred=ui.load_config().get("camera_name"))
        if chosen is None:
            print("Nenhuma câmera escolhida.")
            return 0
        args.camera, name = chosen
        ui.save_config(camera_name=name)
        print(f"Câmera escolhida: {name} (da próxima vez dá pra pular a escolha com --camera {args.camera})")
    try:
        cap = ThreadedCamera(open_camera(args.camera, args.width, args.height, args.fps))
    except CameraError as e:
        print(e)
        return 1

    models = ensure_models(models_dir())
    seg = Segmenter(models["selfie_segmenter.tflite"])
    hands = HandDetector(models["hand_landmarker.task"])
    faces = FaceDetector(models["blaze_face_short_range.tflite"])
    smoother, gesture, ctrl = MaskSmoother(), GestureTrigger(), Controller(args.mode)
    goku_hold = args.goku_hold or ui.load_config().get("goku_hold") or EFFECTS["goku"].HOLD
    vcam = None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    countdown_end = time.monotonic() + COUNTDOWN  # primeira captura de fundo é automática
    grabbed = []
    msg, msg_end = "Saia da frente da câmera", countdown_end
    last_ts, fullscreen = 0, False
    started, seen, log = time.monotonic(), None, None
    if args.debug:
        folder = app_dir() / "debug"
        folder.mkdir(exist_ok=True)
        log_path = folder / time.strftime("gestos-%Y%m%d-%H%M%S.jsonl")
        log = open(log_path, "w", encoding="utf-8")
        print(f"Modo diagnóstico: gravando em {log_path}")

    def say(text, secs=2.0):
        nonlocal msg, msg_end
        msg, msg_end = text, time.monotonic() + secs

    def trigger(now):
        if not ctrl.trigger(now):
            say("Aperte ESPAÇO para capturar o fundo")
        elif not args.mute:
            sound.play(getattr(EFFECTS[ctrl.effect], "SOUND", None))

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
                    say("Fundo capturado! Faça o gesto do efeito")
            elif not capturing:
                mod = EFFECTS[ctrl.effect]
                found = hands.hands(small, ts)
                face = faces.forehead(small, ts) if (getattr(mod, "NEEDS_FACE", False) or args.debug) else None
                fired = gesture.feed(found, now, mod.GESTURE, face=face, hold=goku_hold if ctrl.effect == "goku" else getattr(mod, "HOLD", None))
                if args.debug:
                    seen = (found, face, describe(found, face))
                    log.write(json.dumps({"t": round(now - started, 2), "efeito": ctrl.effect,
                                          "rosto_agora": faces.fresh, "disparou": fired, **seen[2]}) + "\n")
                if fired:
                    trigger(now)

            out = ctrl.render(frame, mask, now)
            if vcam:
                vcam.send(out)

            preview = out.copy()
            if countdown_end is not None and now < countdown_end:
                _text(preview, str(int(countdown_end - now) + 1), big=True)
            if now < msg_end:
                _text(preview, msg)
            if args.debug and seen:
                _draw_debug(preview, *seen)
            cv2.imshow(WINDOW, preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                countdown_end, grabbed = now + COUNTDOWN, []
                say("Saia da frente da câmera", COUNTDOWN)
            elif key == ord("v"):
                trigger(now)
            elif key == ord("r"):
                ctrl.reset(now)
            elif key == ord("m"):
                say(f"Efeito: {NAMES[ctrl.next_effect()]}", 1.5)
            elif key in (ord("+"), ord("="), ord("-")) and ctrl.effect == "goku":
                goku_hold = round(min(3.0, max(0.1, goku_hold + (0.1 if key != ord("-") else -0.1))), 1)
                ui.save_config(goku_hold=goku_hold)
                say(f"Segurar o gesto: {goku_hold:.1f} s".replace(".", ","), 1.5)
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
    finally:
        cap.release()
        seg.close()
        hands.close()
        if log:
            log.close()
        faces.close()
        if vcam:
            vcam.close()
        cv2.destroyAllWindows()
    return 0
