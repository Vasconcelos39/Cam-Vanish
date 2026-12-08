import math

import cv2

import numpy as np
import pytest

from camvanish.compose import blend, fit_background
from camvanish.controller import Controller
from camvanish.effects import EFFECTS
from camvanish.gesture import GestureTrigger, is_v_sign
from camvanish.state import Phase, VanishState


# ---------- compose ----------
def test_blend_extremes_and_half():
    f = np.full((2, 2, 3), 200, np.uint8); b = np.zeros_like(f)
    assert np.array_equal(blend(f, b, np.zeros((2, 2), np.float32)), f)
    assert np.array_equal(blend(f, b, np.ones((2, 2), np.float32)), b)
    assert abs(int(blend(f, b, np.full((2, 2), 0.5, np.float32))[0, 0, 0]) - 100) <= 1


def test_fit_background_resizes_to_frame_shape():
    assert fit_background(np.zeros((480, 640, 3), np.uint8), (720, 1280)).shape == (720, 1280, 3)


# ---------- state ----------
def test_vanish_then_hidden_then_return():
    s = VanishState(2.0)
    assert s.update(0.0) == (Phase.VISIBLE, 0.0)
    s.toggle(10.0)
    ph, t = s.update(11.0); assert ph is Phase.VANISHING and t == pytest.approx(0.5)
    assert s.update(12.5) == (Phase.HIDDEN, 1.0)
    s.toggle(13.0)
    ph, t = s.update(14.0); assert ph is Phase.RETURNING and t == pytest.approx(0.5)
    assert s.update(16.0) == (Phase.VISIBLE, 0.0)


def test_toggle_ignored_mid_transition():
    s = VanishState(2.0); s.toggle(0.0); s.toggle(0.5)
    assert s.update(1.0)[0] is Phase.VANISHING


def test_reset_mid_vanish_returns_from_current_t():
    s = VanishState(2.0); s.toggle(0.0); s.reset(1.0)
    ph, t = s.update(1.0); assert ph is Phase.RETURNING and t == pytest.approx(0.5)


# ---------- effects ----------
@pytest.mark.parametrize("name", ["vanish", "particles", "goku"])  # naruto deixa um tronco: testes próprios
def test_effect_t0_untouched_t1_background(name, scene):
    frame, mask, bg = scene
    render = EFFECTS[name].render
    assert np.array_equal(render(frame, mask, bg, 0.0), frame)
    out = render(frame, mask, bg, 1.0)
    assert np.array_equal(out[mask == 1], bg[mask == 1])
    assert np.array_equal(out[mask == 0], frame[mask == 0])


def test_vanish_outside_mask_never_changes(scene):
    frame, mask, bg = scene
    for t in (0.3, 0.7):
        out = EFFECTS["vanish"].render(frame, mask, bg, t)
        assert np.array_equal(out[mask == 0], frame[mask == 0])


def test_vanish_top_goes_first(scene):
    frame, mask, bg = scene
    out = EFFECTS["vanish"].render(frame, mask, bg, 0.35)
    changed = np.abs(out.astype(int) - frame).max(axis=2) > 40
    rows = np.where(mask.any(axis=1))[0]; mid = rows[len(rows) // 2]
    inside = mask == 1
    assert (changed & inside)[:mid].mean() > (changed & inside)[mid:].mean()   # cabeça some antes dos pés


def test_particles_fragments_fly_right_midway():
    frame = np.full((240, 400, 3), 200, np.uint8); bg = np.full_like(frame, 30)
    mask = np.zeros((240, 400), np.float32); mask[40:200, 100:200] = 1
    out = EFFECTS["particles"].render(frame, mask, bg, 0.5)
    right = np.zeros_like(mask, bool); right[:, np.where(mask.any(0))[0].max() + 2:] = True
    assert np.any(out[right] != frame[right])


# ---------- gesture ----------
def make_hand(index, middle, ring, pinky, spread=True, angle=0.0):
    wrist = (0.5, 0.8)
    pts = [wrist] + [None] * 20
    bases = {1: -0.12, 5: -0.06, 9: -0.02, 13: 0.03, 17: 0.07}
    tilt = {5: -0.4 if spread else 0.0, 9: 0.4 if spread else 0.0, 13: 0.0, 17: 0.0, 1: -0.8}
    flags = {1: 0, 5: index, 9: middle, 13: ring, 17: pinky}
    for mcp, up in flags.items():
        x, y = wrist[0] + bases[mcp], wrist[1] - 0.15
        dx, dy = math.sin(tilt[mcp]), -math.cos(tilt[mcp])
        pts[mcp] = (x, y)
        if up:
            seg = [(x + dx * 0.06 * k, y + dy * 0.06 * k) for k in (1, 2, 3)]
        else:  # dobrado: dedo volta em direção ao pulso
            seg = [(x + dx * 0.04, y + dy * 0.04), (x + dx * 0.02, y + 0.03), (x, y + 0.06)]
        pts[mcp + 1:mcp + 4] = seg
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return [(wrist[0] + (px - wrist[0]) * c - (py - wrist[1]) * s,
             wrist[1] + (px - wrist[0]) * s + (py - wrist[1]) * c) for px, py in pts]


def test_v_sign_variants():
    assert is_v_sign(make_hand(1, 1, 0, 0))
    assert is_v_sign(make_hand(1, 1, 0, 0, angle=40))
    assert not is_v_sign(make_hand(1, 1, 1, 1))
    assert not is_v_sign(make_hand(0, 0, 0, 0))
    assert not is_v_sign(make_hand(1, 1, 0, 0, spread=False))
    assert not is_v_sign(make_hand(1, 1, 0, 0)[:10])


def test_trigger_needs_hold_and_fires_once():
    g = GestureTrigger(hold=0.06, cooldown=1.0); v = [make_hand(1, 1, 0, 0)]
    assert [g.feed(v, i * 0.03) for i in range(6)] == [False, False, True, False, False, False]


def test_trigger_any_hand_and_rearm():
    g = GestureTrigger(hold=0.0, cooldown=1.0); v = [make_hand(1, 1, 0, 0)]
    assert g.feed([], 0.0) is False
    assert g.feed([make_hand(0, 0, 0, 0)] + v, 0.1) is True
    g.feed([], 0.5)
    assert g.feed(v, 0.6) is False  # cooldown
    g.feed([], 1.2)
    assert g.feed(v, 1.3) is True


# ---------- controller ----------
def test_controller_refuses_without_background():
    c = Controller(); assert c.trigger(0.0) is False and c.phase(0.1) is Phase.VISIBLE


def test_controller_full_cycle_and_bg_fit(scene):
    _, mask, bg = scene
    frame = bg.copy(); frame[mask == 1] = 200          # cena real: só a pessoa difere do fundo
    c = Controller("vanish"); c.set_background(bg[:30, :40])
    assert c.trigger(0.0)
    out = c.render(frame, mask, 10.0)
    assert out.shape == frame.shape and np.all(np.abs(out[mask == 1].astype(int) - 30) <= 1)


def test_controller_effect_cycle_blocked_while_hidden(scene):
    c = Controller("vanish")
    assert c.next_effect() == "particles" and c.state.duration == EFFECTS["particles"].DURATION
    assert c.next_effect() == "naruto"
    assert c.next_effect() == "goku"
    assert c.next_effect() == "itachi"
    assert c.next_effect() == "vanish"
    c.set_background(scene[2]); c.trigger(0.0); c.phase(10.0)
    assert c.next_effect() == "vanish"


def test_exposure_gain_matches_darker_background():
    from camvanish.compose import apply_gain, exposure_gain
    frame = np.full((80, 80, 3), (200, 150, 100), np.uint8)
    bg = (frame * 0.7).astype(np.uint8)            # fundo capturado com outra exposição
    mask = np.zeros((80, 80), np.float32); mask[20:60, 20:60] = 1
    out = apply_gain(bg, exposure_gain(frame, bg, mask))
    assert np.abs(out.astype(int) - frame).max() <= 3


def test_exposure_gain_keeps_previous_when_person_covers_all():
    from camvanish.compose import exposure_gain
    f = np.zeros((40, 40, 3), np.uint8)
    prev = np.array([1.2, 1.0, 0.9], np.float32)
    assert np.array_equal(exposure_gain(f, f, np.ones((40, 40), np.float32), prev), prev)


def test_difference_covers_held_object_but_not_far_changes():
    from camvanish.compose import expand_with_difference
    bg = np.full((200, 400, 3), 120, np.uint8)
    frame = bg.copy()
    mask = np.zeros((200, 400), np.float32); mask[40:160, 100:160] = 1
    frame[40:160, 100:160] = 200          # pessoa
    frame[80:120, 164:184] = 30           # garrafa na mão, fora da máscara da IA
    frame[80:120, 360:390] = 30           # mudança longe da pessoa
    frame[10, 10] = 0                     # pixel de ruído
    m = expand_with_difference(frame, bg, mask)
    assert m[100, 174] > 0.9              # garrafa coberta
    assert m[100, 375] < 0.1              # longe: intacto
    assert m[10, 10] < 0.1                # ruído ignorado
    assert m[100, 130] == 1               # pessoa continua coberta


def test_vanish_warp_calms_down_at_the_end(scene):
    frame, mask, bg = scene
    out = EFFECTS["vanish"].render(frame, mask, bg, 0.999)
    assert np.abs(out.astype(int)[mask == 1] - bg[mask == 1]).max() <= 2   # quase no fim: só o fundo, sem distorção



# ---------- naruto ----------
def _shift(hand, dx):
    return [(x + dx, y) for x, y in hand]


def test_palms_together_gesture():
    from camvanish.gesture import palms_together
    hand = make_hand(1, 1, 1, 1)
    assert palms_together([hand, _shift(hand, 0.02)])            # palmas coladas
    assert not palms_together([hand, _shift(hand, 0.5)])         # mãos longe
    assert not palms_together([hand])                            # uma mão só
    assert not palms_together([make_hand(0, 0, 0, 0), _shift(make_hand(0, 0, 0, 0), 0.02)])  # punhos


def _big_scene():
    bg = np.full((360, 640, 3), 90, np.uint8)
    frame = bg.copy(); mask = np.zeros((360, 640), np.float32)
    mask[60:360, 240:400] = 1; frame[mask == 1] = (30, 140, 220)  # pessoa colorida
    return frame, mask, bg


def test_naruto_hidden_shows_background_and_a_log():
    from camvanish.effects import naruto
    frame, mask, bg = _big_scene()
    naruto.start()
    out = naruto.render(frame, mask, bg, 1.0)
    assert not np.any(np.all(out == (30, 140, 220), axis=2))     # pessoa sumiu por completo
    changed = np.any(out != bg, axis=2)
    assert changed[200:360, 280:360].mean() > 0.5               # tronco onde a pessoa estava
    assert not changed[:, :120].any()                           # longe dele: só o fundo


def test_naruto_smoke_hides_the_swap_and_log_stays_put():
    from camvanish.effects import naruto
    frame, mask, bg = _big_scene()
    naruto.start()
    smoky = naruto.render(frame, mask, bg, naruto.SWAP)
    px = smoky[200, 300].astype(int)
    assert px.min() > 160 and px.max() - px.min() < 25         # cinza claro (pessoa/tronco variam >80): fumaça cobre a troca
    moved = np.zeros_like(mask); moved[60:360, 0:160] = 1       # pessoa andou enquanto sumida
    frame2 = bg.copy(); frame2[moved == 1] = (30, 140, 220)
    a = naruto.render(frame, mask, bg, 1.0)
    b = naruto.render(frame2, moved, bg, 1.0)
    assert np.array_equal(a[200:360, 280:360], b[200:360, 280:360])  # tronco não seguiu



# ---------- goku ----------
def test_fingers_on_forehead_gesture():
    from camvanish.gesture import fingers_on_forehead
    hand = make_hand(1, 1, 0, 0, spread=False)
    tip = ((hand[8][0] + hand[12][0]) / 2, (hand[8][1] + hand[12][1]) / 2)
    face_here = (tip[0], tip[1] + 0.02, 0.2)
    assert fingers_on_forehead([hand], face_here)
    assert not fingers_on_forehead([hand], None)                        # sem rosto
    assert not fingers_on_forehead([hand], (0.1, 0.1, 0.2))             # dedos longe da testa
    assert not fingers_on_forehead([make_hand(1, 1, 0, 0)], face_here)  # V aberto não vale


def test_trigger_hold_in_seconds():
    from camvanish.gesture import fingers_on_forehead
    hand = make_hand(1, 1, 0, 0, spread=False)
    tip = ((hand[8][0] + hand[12][0]) / 2, (hand[8][1] + hand[12][1]) / 2)
    g = GestureTrigger(cooldown=0.0)
    fired = [g.feed([hand], i * 0.1, fingers_on_forehead, face=(tip[0], tip[1], 0.2), hold=1.0) for i in range(12)]
    assert fired.index(True) == 10                                      # só depois de 1 s segurando



def test_goku_squeezes_person_into_light():
    from camvanish.effects import goku
    bg = np.full((360, 640, 3), 60, np.uint8); frame = bg.copy()
    mask = np.zeros((360, 640), np.float32); mask[60:360, 240:400] = 1; frame[mask == 1] = (30, 140, 220)
    mid = goku.render(frame, mask, bg, goku.SQUEEZE_END * 0.8)
    assert np.all(mid[200, 245] == 60) or mid[200, 245].max() < 120   # beirada da pessoa: já espremida (fundo/linhas)
    assert mid[200, 320].min() > 180                                   # centro: virou luz
    end = goku.render(frame, mask, bg, 1.0)
    assert np.array_equal(end, np.where(mask[..., None] == 1, bg, frame))  # no fim, só o fundo



def test_controller_learns_background_away_from_person():
    bg = np.zeros((90, 160, 3), np.uint8)
    frame = np.full((90, 160, 3), 100, np.uint8)       # câmera clareou depois da captura
    mask = np.zeros((90, 160), np.float32); mask[20:90, 70:90] = 1
    c = Controller(); c.set_background(bg)
    for i in range(150):
        c.render(frame, mask, 0.0)                      # visível: só aprende
    learned = c._background
    assert learned[5, 5].min() > 95                     # longe da pessoa: acompanhou a câmera
    assert learned[60, 80].max() < 1                    # atrás da pessoa: continua a foto original



def test_noise_level_measures_camera_grain():
    from camvanish.compose import noise_level
    rng = np.random.default_rng(0)
    clean = np.full((360, 640, 3), 120, np.uint8)
    noisy = np.clip(clean + rng.normal(0, 6, clean.shape), 0, 255).astype(np.uint8)
    mask = np.zeros((360, 640), np.float32); mask[100:300, 250:400] = 1
    assert noise_level(clean, mask) < 1
    assert 4 < noise_level(noisy, mask) < 9                     # ~6 de verdade


def test_add_grain_only_where_background_shows():
    from camvanish.compose import add_grain
    bg = np.full((90, 160, 3), 100, np.uint8)
    mask = np.zeros((90, 160), np.float32); mask[30:60, 60:100] = 1
    out = add_grain(bg, mask, 6.0, seed=1)
    assert 4 < out[30:60, 60:100].astype(float).std() < 9        # chiado onde a pessoa estava
    assert np.array_equal(out[:, :40], bg[:, :40])              # longe: intacto
    assert add_grain(bg, mask, None, seed=1) is bg              # câmera sem chiado: nada muda


# ---------- itachi ----------
def test_hands_on_chest_gesture():
    from camvanish.gesture import hands_on_chest
    hand = make_hand(1, 1, 1, 1)
    face = (0.5, 0.2, 0.1)
    assert hands_on_chest([hand, _shift(hand, 0.02)], face)            # mãos se tocando abaixo do queixo
    assert not hands_on_chest([hand, _shift(hand, 0.5)], face)         # mãos longe
    assert not hands_on_chest([hand, _shift(hand, 0.02)], (0.5, 0.6, 0.1))  # na altura do rosto
    assert not hands_on_chest([hand, _shift(hand, 0.02)], (0.1, 0.2, 0.1))  # longe do meio do corpo
    assert not hands_on_chest([hand])


def _itachi_scene():
    frame = np.full((180, 320, 3), 200, np.uint8); bg = np.full_like(frame, 120)
    mask = np.zeros((180, 320), np.float32); mask[30:170, 120:200] = 1
    return frame, mask, bg


def test_itachi_room_turns_red_and_person_is_gone():
    from camvanish.effects import itachi
    frame, mask, bg = _itachi_scene()
    itachi.start()
    assert np.array_equal(itachi.render(frame, mask, bg, 0.0), frame)
    out = itachi.render(frame, mask, bg, 1.0).astype(int)
    b, g, r = out[..., 0], out[..., 1], out[..., 2]
    assert (r > b + 40).mean() > 0.95                                   # sala toda tingida de vermelho
    assert np.abs(out[mask == 1] - out[mask == 0][:1]).max() < 120     # onde a pessoa estava: só sala


def test_itachi_crows_fly_and_return_is_the_same_film():
    from camvanish.effects import itachi
    frame, mask, bg = _itachi_scene()
    itachi.start()
    mid = itachi.render(frame, mask, bg, 0.4)
    assert ((mid.max(axis=2) < 40)).sum() > 200                         # corvos pretos no meio do efeito
    assert np.array_equal(itachi.render(frame, mask, bg, 0.4), mid)     # volta (t descendo) passa pelos mesmos quadros


def test_sounds_are_generated():
    from camvanish import sound
    import wave as wv
    for name in ("poof", "zap", "flutter"):
        with wv.open(sound._file(name)) as f:
            assert f.getnframes() > sound.RATE // 4
    sound.play(None)  # sem som: não faz nada


# ---------- câmera mexida / cenário novo ----------
def _textured(h=180, w=320, seed=0):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (h // 8, w // 8, 3), np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def test_background_follows_small_camera_nudge():
    import cv2
    room = _textured(220, 380)
    bg, frame = room[20:200, 30:350].copy(), room[20:200, 38:358].copy()  # câmera virou 8 px
    mask = np.zeros(frame.shape[:2], np.float32); mask[60:180, 140:200] = 1
    c = Controller("vanish"); c.set_background(bg)
    before = np.abs(c._background.astype(int) - frame)[mask == 0].mean()
    for k in range(60):  # 2 s de vídeo
        c.render(frame, mask, k / 30)
    after = np.abs(c._background.astype(int) - frame)[:, 20:-20].mean()
    assert after < before * 0.4 and not c.scene_changed


def test_new_room_asks_for_new_background():
    mask = np.zeros((180, 320), np.float32); mask[60:180, 140:200] = 1
    c = Controller("vanish"); c.set_background(_textured(seed=1))
    for k in range(30):
        c.render(_textured(seed=2), mask, k / 30)
    assert not c.scene_changed                     # 1 s ainda pode ser luz mudando
    for k in range(30, 90):
        c.render(_textured(seed=2), mask, k / 30)
    assert c.scene_changed


def test_gesture_progress_fills_while_holding():
    g = GestureTrigger(hold=1.0, cooldown=1.0); v = [make_hand(1, 1, 0, 0)]
    g.feed(v, 0.0); g.feed(v, 0.5)
    assert g.progress(0.5) == pytest.approx(0.5)
    g.feed(v, 1.0)
    assert g.progress(1.0) == 0.0                     # disparou: anel some até soltar
    g.feed([], 1.1)
    assert g.progress(1.1) == 0.0


def test_set_effect_only_while_visible(scene):
    frame, mask, bg = scene
    c = Controller("vanish"); c.set_background(bg)
    assert c.set_effect("itachi") == "itachi" and c.state.duration == EFFECTS["itachi"].DURATION
    c.trigger(0.0)
    assert c.set_effect("naruto") == "itachi"
