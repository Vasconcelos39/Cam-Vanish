import cv2
import numpy as np

from .compose import add_grain, apply_gain, expand_with_difference, exposure_gain, fit_background, noise_level
from .effects import EFFECTS, ORDER
from .state import Phase, VanishState

LEARN_RATE = 0.03  # quanto do frame atual entra no fundo guardado por frame (~2-3 s pra acompanhar a câmera)
KEEP_OUT = 0.15  # raio (fração da largura) em volta da pessoa que não é aprendido
TRACK_EVERY = 6  # a cada quantos frames confere se a câmera foi mexida
SCENE_DIFF = 0.55  # fração da área livre muito diferente do fundo = cenário mudou (outra sala, câmera virada)
SCENE_CHECKS = 10  # ...por ~2 s seguidos


class Controller:
    def __init__(self, effect="vanish"):
        self._effect = effect
        self.state = VanishState(EFFECTS[effect].DURATION)
        self._background = None
        self._gain = None
        self._sigma = None  # chiado da câmera (média móvel)
        self._frames = 0
        self._ticks = 0
        self.scene_changed = False  # o app pede pra capturar o fundo de novo
        self._diff_checks = 0

    @property
    def effect(self):
        return self._effect

    @property
    def has_background(self):
        return self._background is not None

    def set_background(self, img):
        self._background = img.astype(np.float32)
        self._gain = None
        self.scene_changed = False
        self._diff_checks = 0
        for mod in EFFECTS.values():
            if hasattr(mod, "prepare"):
                mod.prepare(img.shape)  # texturas prontas antes do primeiro gesto (sem engasgo)

    def _learn(self, frame, mask):
        """Atualiza o fundo guardado onde a pessoa não está: acompanha a câmera reajustando luz/cor."""
        if self._background.shape[:2] != frame.shape[:2]:
            self._background = fit_background(self._background, frame.shape[:2])
        h, w = mask.shape
        sw, sh = max(1, w // 8), max(1, h // 8)
        person = (cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA) > 0.2).astype(np.uint8)
        k = max(1, int(sw * KEEP_OUT)) * 2 + 1
        near = cv2.dilate(person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        free = cv2.resize(1 - near, (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.accumulateWeighted(frame, self._background, LEARN_RATE, mask=free)

    def _track(self, frame, mask):
        """Câmera mexida um pouco: desloca o fundo guardado junto (inclusive atrás de você).
        Cenário bem diferente (outra sala): marca scene_changed pro app pedir uma captura nova."""
        h, w = mask.shape
        if self._background.shape[:2] != (h, w):
            return
        sw, sh = max(8, w // 4), max(8, h // 4)
        small = lambda img: cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        person = small(mask) > 0.2
        free = ~cv2.dilate(person.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        if free.mean() < 0.2:
            return  # você ocupa a tela quase toda: não dá pra comparar
        now = small(frame)
        now *= small(self._background)[free].mean(axis=0) / np.maximum(1.0, now[free].mean(axis=0))  # ignora luz geral
        # 1) câmera deslocou? (a imagem inteira entra: tapar você puxaria a conta pra "não mexeu")
        gray = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        win = cv2.createHanningWindow((sw, sh), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(gray(small(self._background)), gray(now), win)
        if response > 0.15 and 0.3 < abs(dx) + abs(dy) < sw * 0.15:  # deslocou de verdade, e pouco
            move = np.float32([[1, 0, dx * w / sw], [0, 1, dy * h / sh]])
            self._background = cv2.warpAffine(self._background, move, (w, h), borderMode=cv2.BORDER_REPLICATE)
        # 2) mesmo alinhado, a sala é outra?
        different = (np.abs(now - small(self._background)).max(axis=2)[free] > 50).mean() > SCENE_DIFF
        self._diff_checks = self._diff_checks + 1 if different else 0
        self.scene_changed = self._diff_checks >= SCENE_CHECKS  # tem que durar: luz acendendo passa sozinha

    def set_effect(self, name):
        if self.state.phase is Phase.VISIBLE and name in EFFECTS:
            self._effect = name
            self.state.duration = EFFECTS[name].DURATION
        return self._effect

    def next_effect(self):
        if self.state.phase is Phase.VISIBLE:
            self._effect = ORDER[(ORDER.index(self._effect) + 1) % len(ORDER)]
            self.state.duration = EFFECTS[self._effect].DURATION
        return self._effect

    def trigger(self, now):
        if not self.has_background:
            return False
        mod = EFFECTS[self._effect]
        if self.state.phase is Phase.VISIBLE and hasattr(mod, "start"):
            mod.start()  # efeito com memória (ex.: onde o tronco fica) começa do zero
        self.state.toggle(now)
        return True

    def reset(self, now):
        self.state.reset(now)

    def phase(self, now):
        return self.state.update(now)[0]

    def render(self, frame, mask, now):
        phase, t = self.state.update(now)
        if not self.has_background:
            return frame
        self._ticks += 1
        if self._ticks % TRACK_EVERY == 0:
            self._track(frame, mask)
        if not self._diff_checks:  # cenário muito diferente: não mistura a sala nova no fundo antigo
            self._learn(frame, mask)
        if phase is Phase.VISIBLE:
            return frame
        bg = self._background.astype(np.uint8)
        self._gain = exposure_gain(frame, bg, mask, self._gain)
        bg = apply_gain(bg, self._gain)
        mask = expand_with_difference(frame, bg, mask, near=0.25)  # pega braço solto e sombra
        level = noise_level(frame, mask) if self._frames % 5 == 0 else None  # chiado muda devagar
        if level is not None:
            self._sigma = level if self._sigma is None else 0.9 * self._sigma + 0.1 * level
        self._frames += 1
        bg = add_grain(bg, mask, self._sigma, self._frames)  # fundo guardado é liso; a câmera tem chiado
        return EFFECTS[self._effect].render(frame, mask, bg, t)
