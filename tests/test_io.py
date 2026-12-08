from pathlib import Path

import numpy as np
import pytest

import camvanish.app as app
from camvanish.output import CameraError, VirtualOutput, open_camera
from camvanish.vision import MODELS, FaceDetector, HandDetector, MaskSmoother, Segmenter, ensure_models


def test_virtual_output_falls_back_when_obs_missing(capsys):
    def boom(**kw):
        raise RuntimeError("OBS não instalado")
    out = VirtualOutput(64, 48, 30, factory=boom)
    assert out.active is False
    out.send(np.zeros((48, 64, 3), np.uint8))
    assert "indisponível" in capsys.readouterr().out


def test_virtual_output_sends_rgb_resized():
    sent = []

    class Fake:
        def __init__(self, **kw): self.device = "fake"
        def send(self, f): sent.append(f)
    out = VirtualOutput(64, 48, 30, factory=Fake)
    frame = np.zeros((96, 128, 3), np.uint8); frame[..., 0] = 255  # azul em BGR
    out.send(frame)
    assert sent[0].shape == (48, 64, 3) and sent[0][0, 0, 2] == 255


def test_open_camera_bad_index_raises():
    with pytest.raises(CameraError):
        open_camera(97, 640, 480, 30)


def test_main_returns_1_on_camera_error(monkeypatch, capsys):
    def fail(*a):
        raise CameraError("sem webcam")
    monkeypatch.setattr(app, "open_camera", fail)
    assert app.main(["--no-virtual", "--camera", "0", "--mode", "vanish"]) == 1 and "sem webcam" in capsys.readouterr().out


def test_parse_args_defaults():
    a = app.parse_args([])
    assert (a.camera, a.width, a.height, a.fps, a.mode, a.no_virtual, a.debug) == (None, 1280, 720, 30, None, False, False)


def test_smoother_range_and_shape_reset():
    s = MaskSmoother()
    for _ in range(10):
        out = s.smooth(np.ones((20, 20), np.float32))
    assert out.dtype == np.float32 and out.max() <= 1 and out[10, 10] > 0.99
    assert s.smooth(np.zeros((5, 5), np.float32)).shape == (5, 5)


def test_smoother_makes_weak_body_solid_and_covers_edge():
    raw = np.zeros((100, 200), np.float32); raw[30:70, 80:120] = 0.6  # IA "meio confiante"
    m = MaskSmoother().smooth(raw)
    assert m[50, 100] > 0.99            # dentro: sólido, sem fantasma
    assert m[50, 121] > 0.9             # logo fora da borda: coberto
    assert m[5, 5] < 0.01               # longe: intacto


def test_smoother_follows_motion_instantly_and_lingers():
    s = MaskSmoother()
    a = np.zeros((100, 200), np.float32); a[30:70, 20:60] = 0.9
    b = np.zeros((100, 200), np.float32); b[30:70, 120:160] = 0.9  # pessoa pulou pro lado
    s.smooth(a); m = s.smooth(b)
    assert m[50, 140] > 0.99        # chegou: coberto já no mesmo frame
    assert m[50, 40] > 0.5          # saiu: ainda coberto por um instante
    for _ in range(20): m = s.smooth(b)
    assert m[50, 40] < 0.05         # depois some


def test_ensure_models_skips_existing(tmp_path, monkeypatch):
    for n in MODELS:
        (tmp_path / n).write_bytes(b"x")
    monkeypatch.setattr("urllib.request.urlretrieve", lambda *a, **k: pytest.fail("baixou"))
    assert set(ensure_models(tmp_path)) == set(MODELS)


def test_models_run_on_blank_frame():  # baixa os modelos de verdade na 1ª vez
    paths = ensure_models(Path(__file__).resolve().parent.parent / "models")
    seg, hd = Segmenter(paths["selfie_segmenter.tflite"]), HandDetector(paths["hand_landmarker.task"])
    f = np.zeros((240, 320, 3), np.uint8)
    m = seg.mask(f, 1)
    assert m.shape == (240, 320) and m.mean() < 0.5  # frame preto: quase nada de "pessoa"
    assert hd.hands(f, 1) == []
    fd = FaceDetector(paths["blaze_face_short_range.tflite"])
    assert fd.forehead(f, 1) is None                    # frame preto: sem rosto
    fd._last, fd._last_ts = (0.5, 0.3, 0.2), 1          # rosto visto há pouco...
    assert fd.forehead(f, 1000) == (0.5, 0.3, 0.2)      # ...mão tapou: usa a memória
    assert fd.forehead(f, 3000) is None                 # memória vence depois de 1,5 s
    seg.close(); hd.close(); fd.close()


def test_list_cameras_hides_our_own_virtual_output():
    from camvanish.output import list_cameras
    names = ["Galaxy (Câmera Virtual do Windows)", "Logi C270 HD WebCam", "OBS Virtual Camera"]
    assert list_cameras(names) == [(0, names[0]), (1, "Logi C270 HD WebCam")]


def test_choose_camera_single_usable_skips_window(monkeypatch):
    import camvanish.picker as picker
    class Cap:
        def release(self): pass
    def fake_open(i, *a):
        if i == 2: raise CameraError("ocupada")
        return Cap()
    monkeypatch.setattr(picker, "open_camera", fake_open)
    assert picker.choose_camera([(1, "Logi"), (2, "Ocupada")]) == (1, "Logi")
    assert picker.choose_camera([]) is None


def test_picker_layout_and_click_hit():
    from camvanish.picker import _hit, _layout
    w, h, boxes = _layout(3)
    assert len(boxes) == 3 and all(x1 <= w and y1 <= h for _, _, x1, y1 in boxes)
    x0, y0, x1, y1 = boxes[1]
    assert _hit(boxes, (x0 + x1) // 2, (y0 + y1) // 2) == 1 and _hit(boxes, 1, 1) is None


def test_ui_text_draws_accents_and_config_roundtrip(tmp_path, monkeypatch):
    from camvanish import ui
    img = np.zeros((60, 300, 3), np.uint8)
    w, h = ui.text(img, "Partículas câmera", (5, 5), 20)
    assert w > 50 and img.max() > 200                     # desenhou algo claro
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    ui.save_config(camera_name="Logi C270 HD WebCam")
    assert ui.load_config()["camera_name"] == "Logi C270 HD WebCam"


def test_describe_reports_finger_measures():
    from camvanish.gesture import describe
    from tests.test_core import make_hand
    info = describe([make_hand(1, 1, 0, 0, spread=False)], (0.5, 0.3, 0.2))
    assert info["maos"] == 1 and info["m0"]["indicador"] > 1.1 and info["m0"]["abertura"] < 1.2
    assert describe([], None) == {"maos": 0, "testa": None}


def test_update_version_compare():
    from camvanish.update import newer
    assert newer("v0.7.0", "0.6.0") and newer("v0.6.1", "0.6.0") and newer("v1.0.0", "0.9.9")
    assert not newer("v0.6.0", "0.6.0") and not newer("v0.5.9", "0.6.0") and not newer("lixo", "0.6.0")


def test_overlays_draw_without_crashing():
    from camvanish import overlay
    from camvanish.effects import EFFECTS, ORDER
    img = np.zeros((360, 640, 3), np.uint8)
    overlay.gesture_ring(img, (0.5, 0.5), 0.6)
    overlay.status_dot(img, True)
    overlay.help_panel(img, [(k, EFFECTS[k].NAME, EFFECTS[k].HINT) for k in ORDER], "goku", app.KEYS)
    assert img.any()
    assert overlay.hands_center([]) is None and overlay.hands_center([[(0.2, 0.4), (0.4, 0.6)]]) == pytest.approx((0.3, 0.5))


def test_effect_picker_lines_fit():
    import camvanish.picker as picker
    assert all(len(line) <= 34 for line in picker._wrap("Encoste as duas mãos na frente do peito e espere"))
