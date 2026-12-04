# Cam Vanish Fase 1 — Plano de implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** App de webcam em Python que faz a pessoa sumir (efeitos Vanish e Partículas) disparado pelo gesto "V", com saída em câmera virtual do OBS.

**Architecture:** Núcleo puro e testável (composição, máquina de estados, efeitos, gesto, controlador) em NumPy, sem câmera. Uma casca fina (`vision.py`, `output.py`, `app.py`) liga MediaPipe, OpenCV e pyvirtualcam ao núcleo. Cada efeito é uma função pura `render(frame, mask, background, t) -> frame` registrada num dicionário.

**Tech Stack:** Python 3.13 (venv em `.venv`), opencv-python, mediapipe (Tasks API), numpy, pyvirtualcam, pytest.

**Spec:** `docs/superpowers/specs/2026-12-04-cam-vanish-fase1-design.md`

## Global Constraints

- Todo código escrito do zero; nada copiado de Nicovic17/vanish_webcam. Licença MIT (já no repo).
- Pacote `camvanish/`, testes em `tests/`, rodar com `.venv/Scripts/python -m pytest` e o app com `.venv/Scripts/python -m camvanish`.
- Frames são `np.uint8` BGR `(H, W, 3)`; máscaras são `np.float32` `(H, W)` em `[0, 1]` (1 = pessoa).
- Durações: Vanish 3.5 s, Partículas 2.0 s. Voltar (reaparecer) usa a mesma duração, com `t` indo de 1 → 0.
- Preview mostra só vídeo; texto (contagem regressiva, avisos) só no preview, nunca na câmera virtual.
- Sem som, sem .exe, sem telemetria.
- Commits terminam com `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Disparar efeito (V ou tecla) antes de capturar o fundo → não dispara, preview avisa "Aperte ESPAÇO para capturar o fundo"; nada quebra. (Task 6)
2. Fundo com tamanho diferente do frame (câmera reabriu em outra resolução) → fundo é redimensionado, sem exceção. (Task 1)
3. Nenhuma mão, duas mãos, ou mão parcial → sem disparo e sem exceção; V em qualquer uma das mãos dispara. (Task 5)
4. OBS não instalado / câmera virtual ocupada → app segue só com preview e imprime um aviso. (Task 8)
5. Webcam não abre ou índice inválido → mensagem clara e saída com código 1, sem traceback. (Task 8)

---

### Task 1: Esqueleto do projeto + composição

**Files:**
- Create: `requirements.txt`, `.gitignore`, `camvanish/__init__.py`, `camvanish/compose.py`
- Test: `tests/test_compose.py`

**Interfaces:**
- Produces:
  - `fit_background(background: np.ndarray, shape: tuple[int, int]) -> np.ndarray` — redimensiona (cv2.resize) se `background.shape[:2] != shape`, senão devolve o mesmo.
  - `blend(frame: np.ndarray, background: np.ndarray, alpha: np.ndarray) -> np.ndarray` — `alpha` float32 `(H,W)` em [0,1]; devolve uint8 `frame*(1-alpha) + background*alpha`.

- [ ] **Step 1:** `requirements.txt` com `opencv-python`, `mediapipe`, `numpy`, `pyvirtualcam`, `pytest` (versões mínimas que instalaram no venv). `.gitignore`: `.venv/`, `__pycache__/`, `models/`, `*.pyc`, `.pytest_cache/`.
- [ ] **Step 2: Testes que falham**

```python
def test_blend_alpha_zero_keeps_frame():
    f = np.full((4, 4, 3), 200, np.uint8); b = np.zeros_like(f)
    assert np.array_equal(blend(f, b, np.zeros((4, 4), np.float32)), f)

def test_blend_alpha_one_shows_background():
    f = np.full((4, 4, 3), 200, np.uint8); b = np.full_like(f, 10)
    assert np.array_equal(blend(f, b, np.ones((4, 4), np.float32)), b)

def test_blend_half_mixes():
    f = np.full((2, 2, 3), 200, np.uint8); b = np.zeros_like(f)
    out = blend(f, b, np.full((2, 2), 0.5, np.float32))
    assert out.dtype == np.uint8 and abs(int(out[0, 0, 0]) - 100) <= 1

def test_fit_background_resizes_to_frame_shape():
    bg = np.zeros((480, 640, 3), np.uint8)
    assert fit_background(bg, (720, 1280)).shape == (720, 1280, 3)
```

- [ ] **Step 3:** rodar `.venv/Scripts/python -m pytest tests/test_compose.py -v` → FAIL (import).
- [ ] **Step 4:** implementar `compose.py`.
- [ ] **Step 5:** rodar de novo → PASS. Commit `feat: esqueleto e composição de frames`.

### Task 2: Máquina de estados do sumiço

**Files:**
- Create: `camvanish/state.py`
- Test: `tests/test_state.py`

**Interfaces:**
- Produces:
  - `class Phase(Enum): VISIBLE, VANISHING, HIDDEN, RETURNING`
  - `class VanishState(duration: float)` com:
    - `toggle(now: float) -> None` — VISIBLE→VANISHING, HIDDEN→RETURNING; ignorado durante transição.
    - `reset(now: float) -> None` — HIDDEN ou VANISHING → RETURNING (partindo do `t` atual); VISIBLE fica.
    - `update(now: float) -> tuple[Phase, float]` — devolve fase e `t` ∈ [0,1] (quanto a pessoa está sumida). VANISHING: `t = (now-start)/duration`; ao chegar em 1 vira HIDDEN (t=1). RETURNING: `t` cai até 0 e vira VISIBLE (t=0).
    - `duration` é atributo público e mutável (troca de efeito).

- [ ] **Step 1: Testes que falham**

```python
def test_starts_visible():
    assert VanishState(2.0).update(0.0) == (Phase.VISIBLE, 0.0)

def test_vanish_progresses_then_hidden():
    s = VanishState(2.0); s.toggle(10.0)
    ph, t = s.update(11.0); assert ph is Phase.VANISHING and t == pytest.approx(0.5)
    assert s.update(12.5) == (Phase.HIDDEN, 1.0)

def test_toggle_from_hidden_returns():
    s = VanishState(2.0); s.toggle(0.0); s.update(3.0); s.toggle(3.0)
    ph, t = s.update(4.0); assert ph is Phase.RETURNING and t == pytest.approx(0.5)
    assert s.update(6.0) == (Phase.VISIBLE, 0.0)

def test_toggle_ignored_mid_transition():
    s = VanishState(2.0); s.toggle(0.0); s.toggle(0.5)
    assert s.update(1.0)[0] is Phase.VANISHING

def test_reset_mid_vanish_returns_from_current_t():
    s = VanishState(2.0); s.toggle(0.0); s.update(1.0); s.reset(1.0)
    ph, t = s.update(1.0); assert ph is Phase.RETURNING and t == pytest.approx(0.5)
```

- [ ] **Step 2:** rodar → FAIL. **Step 3:** implementar. **Step 4:** PASS. **Step 5:** commit `feat: máquina de estados do sumiço`.

### Task 3: Efeito Vanish (dissolve) + registro de efeitos

**Files:**
- Create: `camvanish/effects/__init__.py`, `camvanish/effects/dissolve.py`
- Test: `tests/test_effects.py`

**Interfaces:**
- Consumes: `blend`, `fit_background` (Task 1).
- Produces:
  - Tipo `Effect = Callable[[np.ndarray, np.ndarray, np.ndarray, float], np.ndarray]` (`frame, mask, background, t`).
  - `dissolve.render(frame, mask, background, t) -> np.ndarray`; `dissolve.DURATION = 3.5`.
  - `effects.EFFECTS: dict[str, tuple[Effect, float]]` com `"vanish": (dissolve.render, 3.5)` (Task 4 adiciona `"particles"`).
  - `effects.ORDER: list[str]` = ordem para a tecla M.

Algoritmo do dissolve (o build decide o resto): campo de ruído fixo por resolução (gerado uma vez com seed 7, suavizado com `cv2.GaussianBlur`, cacheado por shape). Valor por pixel `v = 0.65*(y/H) invertido de modo que a base some primeiro + 0.35*ruído`, normalizado em [0,1]. Quantidade sumida `h = clip((t*1.15 - v)/0.08, 0, 1)`; `alpha = mask * h`. Faixa da borda (0 < h < 1 dentro da máscara) ganha um brilho ciano somado (aditivo, saturando em 255).

- [ ] **Step 1: Testes que falham** (frame 60×80, máscara = retângulo central de 1s, fundo = cor sólida diferente do frame)

```python
@pytest.mark.parametrize("name", ["vanish"])
def test_t0_is_untouched(name, scene):
    frame, mask, bg = scene
    assert np.array_equal(EFFECTS[name][0](frame, mask, bg, 0.0), frame)

@pytest.mark.parametrize("name", ["vanish"])
def test_t1_shows_background_where_person_was(name, scene):
    frame, mask, bg = scene
    out = EFFECTS[name][0](frame, mask, bg, 1.0)
    assert np.array_equal(out[mask == 1], bg[mask == 1])

@pytest.mark.parametrize("name", ["vanish"])
def test_outside_mask_never_changes(name, scene):
    frame, mask, bg = scene
    for t in (0.3, 0.7):
        out = EFFECTS[name][0](frame, mask, bg, t)
        assert np.array_equal(out[mask == 0], frame[mask == 0])

def test_vanish_bottom_goes_first(scene):
    frame, mask, bg = scene
    out = EFFECTS["vanish"][0](frame, mask, bg, 0.35)
    changed = np.any(out != frame, axis=2) & (mask == 1)
    rows = np.where(mask.any(axis=1))[0]; mid = rows[len(rows)//2]
    assert changed[mid:].mean() > changed[:mid].mean()
```

- [ ] **Step 2:** FAIL. **Step 3:** implementar. **Step 4:** PASS. **Step 5:** commit `feat: efeito vanish (dissolve)`.

### Task 4: Efeito Partículas

**Files:**
- Create: `camvanish/effects/particles.py`; Modify: `camvanish/effects/__init__.py` (registrar `"particles"`, ORDER = `["vanish", "particles"]`)
- Test: `tests/test_effects.py` (adicionar `"particles"` aos parametrize + teste próprio)

**Interfaces:**
- Produces: `particles.render(frame, mask, background, t)`, `particles.DURATION = 2.0`.

Algoritmo (sem estado entre frames): grade de células de 10 px. Cada célula `i` tem, a partir de uma seed fixa por shape, `start_i = 0.55 * (1 - x_i/W) + 0.1*rand` (lado direito sai primeiro, voando para a direita) e velocidade `v_i ∈ [0.6, 1.4]`. Progresso local `p = clip((t - start_i)/0.45, 0, 1)`. Pessoa: pixels das células com `p > 0` viram fundo (`alpha = mask` na célula). Fragmento: para células com `0 < p < 1` e máscara média > 0.3, desenha o bloco original da pessoa deslocado `dx = p * 0.35 * W * v_i`, `dy = -p * 0.05 * H * (v_i - 1)`, com opacidade `1 - p` e tingido em direção a uma cor da paleta `[(255,200,80),(80,180,255),(255,90,200)]` (BGR) por `0.5*p`. Com `t == 1`, todas as células têm `p == 1` (sem fragmentos visíveis), garantindo o teste de t=1.

- [ ] **Step 1: Teste próprio que falha**

```python
def test_particles_fragments_appear_outside_person_midway(scene):
    frame, mask, bg = scene
    out = EFFECTS["particles"][0](frame, mask, bg, 0.5)
    right_of_person = np.zeros_like(mask, bool); right_of_person[:, int(np.where(mask.any(0))[0].max()) + 2:] = True
    assert np.any(out[right_of_person] != frame[right_of_person])
```

Nota: os fragmentos aparecem fora da máscara — então `test_outside_mask_never_changes` vale só para `"vanish"`; para `"particles"` os testes de t=0 e t=1 sim.
- [ ] **Step 2:** FAIL. **Step 3:** implementar. **Step 4:** PASS (todos os testes de efeitos). **Step 5:** commit `feat: efeito partículas`.

### Task 5: Detector do gesto V

**Files:**
- Create: `camvanish/gesture.py`
- Test: `tests/test_gesture.py`

**Interfaces:**
- Produces:
  - `Hand = list[tuple[float, float]]` (21 pontos normalizados, ordem do MediaPipe).
  - `is_v_sign(hand: Hand) -> bool` — usa distâncias ao pulso (0), invariante a rotação: indicador (tip 8 / pip 6) e médio (12 / 10) estendidos se `d(0,tip) > 1.1*d(0,pip)`; anelar (16/14) e mindinho (20/18) dobrados se `d(0,tip) < d(0,pip)`; e dedos abertos: `d(8,12) > 1.0*d(5,9)`. Mão com menos de 21 pontos → False.
  - `class GestureTrigger(hold_frames: int = 5, cooldown: float = 1.5)` com `feed(hands: list[Hand], now: float) -> bool` — True uma única vez quando alguma mão faz V por `hold_frames` frames seguidos e passou o cooldown desde o último disparo; precisa soltar o gesto antes de disparar de novo.

- [ ] **Step 1: Testes que falham** — o arquivo define helper `make_hand(index_up, middle_up, ring_up, pinky_up, spread=True, angle=0.0)` que monta 21 pontos (pulso em (0.5,0.8), cada dedo com mcp/pip/dip/tip em linha; dedo dobrado tem tip mais perto do pulso que o pip; rotaciona tudo por `angle` em torno do pulso).

```python
def test_v_sign_detected():           assert is_v_sign(make_hand(1, 1, 0, 0))
def test_v_sign_rotated():            assert is_v_sign(make_hand(1, 1, 0, 0, angle=40))
def test_open_palm_not_v():           assert not is_v_sign(make_hand(1, 1, 1, 1))
def test_fist_not_v():                assert not is_v_sign(make_hand(0, 0, 0, 0))
def test_fingers_together_not_v():    assert not is_v_sign(make_hand(1, 1, 0, 0, spread=False))
def test_partial_hand_not_v():        assert not is_v_sign(make_hand(1, 1, 0, 0)[:10])

def test_trigger_needs_hold_and_fires_once():
    g = GestureTrigger(hold_frames=3, cooldown=1.0); v = [make_hand(1, 1, 0, 0)]
    assert [g.feed(v, i * 0.03) for i in range(6)] == [False, False, True, False, False, False]

def test_trigger_no_hands_and_any_hand():
    g = GestureTrigger(hold_frames=1, cooldown=0.0)
    assert g.feed([], 0.0) is False
    assert g.feed([make_hand(0, 0, 0, 0), make_hand(1, 1, 0, 0)], 0.1) is True

def test_trigger_rearms_after_release_and_cooldown():
    g = GestureTrigger(hold_frames=1, cooldown=1.0); v = [make_hand(1, 1, 0, 0)]
    assert g.feed(v, 0.0); g.feed([], 0.5)
    assert g.feed(v, 0.6) is False   # cooldown
    g.feed([], 1.2); assert g.feed(v, 1.3) is True
```

- [ ] **Step 2:** FAIL. **Step 3:** implementar. **Step 4:** PASS. **Step 5:** commit `feat: detecção do gesto V`.

### Task 6: Controlador (liga estado + efeitos + fundo)

**Files:**
- Create: `camvanish/controller.py`
- Test: `tests/test_controller.py`

**Interfaces:**
- Consumes: `VanishState`, `Phase` (Task 2), `EFFECTS`, `ORDER` (Tasks 3–4), `fit_background` (Task 1).
- Produces: `class Controller(effect: str = "vanish")` com:
  - `has_background: bool` (property); `set_background(img) -> None`.
  - `effect: str` (property); `next_effect() -> str` — só troca quando fase é VISIBLE; ajusta `state.duration`.
  - `trigger(now) -> bool` — False sem fundo (e não muda nada); senão `state.toggle(now)` e True.
  - `reset(now) -> None`.
  - `render(frame, mask, now) -> np.ndarray` — VISIBLE ou sem fundo: devolve `frame` intacto; senão aplica o efeito atual com o `t` de `state.update(now)` e o fundo ajustado ao frame.
  - `phase(now) -> Phase`.

- [ ] **Step 1: Testes que falham**

```python
def test_trigger_without_background_refuses(scene):
    c = Controller(); assert c.trigger(0.0) is False and c.phase(0.1) is Phase.VISIBLE

def test_full_cycle_shows_background_when_hidden(scene):
    frame, mask, bg = scene; c = Controller("vanish"); c.set_background(bg)
    assert c.trigger(0.0)
    out = c.render(frame, mask, 10.0)
    assert np.array_equal(out[mask == 1], bg[mask == 1])

def test_background_of_other_size_is_fitted(scene):
    frame, mask, _ = scene; c = Controller(); c.set_background(np.zeros((30, 40, 3), np.uint8))
    c.trigger(0.0); assert c.render(frame, mask, 10.0).shape == frame.shape

def test_next_effect_cycles_and_sets_duration():
    c = Controller("vanish"); assert c.next_effect() == "particles"; assert c.next_effect() == "vanish"

def test_next_effect_blocked_while_hidden(scene):
    _, _, bg = scene; c = Controller("vanish"); c.set_background(bg); c.trigger(0.0); c.phase(10.0)
    assert c.next_effect() == "vanish"
```

`scene` vira fixture compartilhada em `tests/conftest.py` (mover das Tasks 3–4).
- [ ] **Step 2:** FAIL. **Step 3:** implementar. **Step 4:** PASS. **Step 5:** commit `feat: controlador do app`.

### Task 7: Visão (MediaPipe) + download dos modelos

**Files:**
- Create: `camvanish/vision.py`, `camvanish/models.py`
- Test: `tests/test_vision.py`

**Interfaces:**
- Produces:
  - `models.MODELS = {"selfie_segmenter.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite", "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"}`
  - `models.ensure_models(folder: Path) -> dict[str, Path]` — baixa (urllib) só o que falta, em arquivo `.part` renomeado no fim; imprime "Baixando modelo X..." .
  - `class MaskSmoother(alpha: float = 0.6)` com `smooth(raw: np.ndarray) -> np.ndarray` — `GaussianBlur` 7×7 + média exponencial temporal (`out = alpha*novo + (1-alpha)*anterior`), reinicia se o shape muda.
  - `class Segmenter(model: Path)` com `mask(frame_bgr) -> np.ndarray` float32 (H,W) — `ImageSegmenter` em modo VIDEO, `output_confidence_masks=True`, usa a máscara da pessoa (verificar no build qual índice é pessoa no selfie_segmenter e inverter se preciso).
  - `class HandDetector(model: Path, max_hands: int = 2)` com `hands(frame_bgr, ts_ms: int) -> list[Hand]` — `HandLandmarker` em modo VIDEO; timestamps estritamente crescentes.
  - Ambos com `close()`.

- [ ] **Step 1: Testes que falham**

```python
def test_smoother_converges_and_stays_in_range():
    s = MaskSmoother(alpha=0.5); m = np.ones((20, 20), np.float32)
    for _ in range(10): out = s.smooth(m)
    assert out.dtype == np.float32 and out.min() >= 0 and out.max() <= 1 and out[10, 10] > 0.99

def test_smoother_resets_on_shape_change():
    s = MaskSmoother(); s.smooth(np.ones((10, 10), np.float32))
    assert s.smooth(np.zeros((5, 5), np.float32)).shape == (5, 5)

def test_ensure_models_skips_existing(tmp_path, monkeypatch):
    for n in MODELS: (tmp_path / n).write_bytes(b"x")
    monkeypatch.setattr("urllib.request.urlretrieve", lambda *a, **k: pytest.fail("baixou"))
    assert set(ensure_models(tmp_path)) == set(MODELS)

@pytest.mark.slow
def test_segmenter_and_hands_run_on_blank_frame(tmp_path):
    paths = ensure_models(Path("models"))
    seg, hd = Segmenter(paths["selfie_segmenter.tflite"]), HandDetector(paths["hand_landmarker.task"])
    f = np.zeros((240, 320, 3), np.uint8)
    assert seg.mask(f).shape == (240, 320) and hd.hands(f, 1) == []
```

Registrar o marcador `slow` em `pytest.ini` (roda por padrão; dá pra pular com `-m "not slow"`).
- [ ] **Step 2:** FAIL. **Step 3:** implementar. **Step 4:** PASS (com internet para o teste slow). **Step 5:** commit `feat: segmentação e mãos via MediaPipe`.

### Task 8: Câmera e saída virtual

**Files:**
- Create: `camvanish/output.py`
- Test: `tests/test_output.py`

**Interfaces:**
- Produces:
  - `class CameraError(Exception)`.
  - `open_camera(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture` — usa `cv2.CAP_DSHOW` no Windows; lança `CameraError("Não consegui abrir a webcam {index}...")` se não abrir ou se o primeiro `read()` falhar.
  - `class VirtualOutput(width, height, fps, factory=pyvirtualcam.Camera)` com `send(frame_bgr) -> None` (converte para RGB, redimensiona se preciso), `active: bool`, `device: str | None`, `close()`. Se `factory` lançar, `active=False`, imprime `Aviso: câmera virtual indisponível (<erro>). Seguindo só com o preview.` e `send` vira no-op. Usa `backend="obs"`.

- [ ] **Step 1: Testes que falham**

```python
def test_virtual_output_falls_back_when_obs_missing(capsys):
    def boom(**kw): raise RuntimeError("OBS não instalado")
    out = VirtualOutput(64, 48, 30, factory=boom)
    assert out.active is False; out.send(np.zeros((48, 64, 3), np.uint8))
    assert "indisponível" in capsys.readouterr().out

def test_virtual_output_sends_rgb_resized():
    sent = []
    class Fake:
        def __init__(self, **kw): self.device = "fake"
        def send(self, f): sent.append(f)
        def sleep_until_next_frame(self): pass
        def close(self): pass
    out = VirtualOutput(64, 48, 30, factory=Fake)
    frame = np.zeros((96, 128, 3), np.uint8); frame[..., 0] = 255   # azul em BGR
    out.send(frame)
    assert sent[0].shape == (48, 64, 3) and sent[0][0, 0, 2] == 255   # azul no canal B do RGB

def test_open_camera_bad_index_raises():
    with pytest.raises(CameraError): open_camera(97, 640, 480, 30)
```

- [ ] **Step 2:** FAIL. **Step 3:** implementar. **Step 4:** PASS. **Step 5:** commit `feat: webcam e câmera virtual com fallback`.

### Task 9: Loop do app, CLI e README

**Files:**
- Create: `camvanish/app.py`, `camvanish/__main__.py`, `README.md`, `rodar.bat`
- Test: `tests/test_app.py`

**Interfaces:**
- Consumes: tudo acima.
- Produces:
  - `parse_args(argv: list[str] | None) -> argparse.Namespace` — `--camera 0`, `--width 1280`, `--height 720`, `--fps 30`, `--mode {vanish,particles}` (padrão `vanish`), `--no-virtual`.
  - `main(argv=None) -> int` — retorna 1 com mensagem em `CameraError`.
  - Loop: ler frame → `MaskSmoother.smooth(Segmenter.mask)` → `HandDetector.hands` (ts em ms monotônico) → `GestureTrigger.feed` → `Controller.trigger` → `Controller.render` → `VirtualOutput.send(out)` → preview = cópia de `out` + overlay (contagem regressiva / "Aperte ESPAÇO..." por 2 s quando trigger recusado / nome do efeito por 1,5 s ao trocar com M) → `cv2.imshow("Cam Vanish", ...)`.
  - Captura de fundo: SPACE inicia contagem de 3 s; ao zerar, média de 10 frames seguintes vira o fundo. No primeiro start, a contagem começa sozinha.
  - Teclas: SPACE, V (trigger), R (reset), M (next_effect), F (tela cheia do preview), Q/ESC (sair). Fechar a janela também sai.
  - `rodar.bat`: cria `.venv` com `py -3.13` se não existir, instala `requirements.txt`, roda `python -m camvanish %*`.
  - README em português: o que é, créditos de inspiração (funcionalidade do VanishCam, código próprio), requisitos (Windows, webcam, OBS instalado), como rodar, teclas, gesto V, como selecionar "OBS Virtual Camera" no Discord/Zoom, licença MIT.

- [ ] **Step 1: Testes que falham**

```python
def test_parse_args_defaults():
    a = parse_args([]); assert (a.camera, a.width, a.height, a.fps, a.mode, a.no_virtual) == (0, 1280, 720, 30, "vanish", False)

def test_main_returns_1_on_camera_error(monkeypatch, capsys):
    import camvanish.app as app
    monkeypatch.setattr(app, "open_camera", lambda *a: (_ for _ in ()).throw(CameraError("sem webcam")))
    assert app.main(["--no-virtual"]) == 1 and "sem webcam" in capsys.readouterr().out
```

- [ ] **Step 2:** FAIL. **Step 3:** implementar. **Step 4:** PASS + suíte inteira verde.
- [ ] **Step 5: Verificação manual (precisa do Pedro na frente da câmera):** rodar `rodar.bat`; sair da frente na contagem; voltar; fazer V → some de baixo pra cima; V de novo → volta; M → Partículas; V → quebra em fragmentos pra direita; R → volta; no Discord, escolher "OBS Virtual Camera" e ver o mesmo vídeo sem textos.
- [ ] **Step 6:** commit `feat: app completo da fase 1` e push.
