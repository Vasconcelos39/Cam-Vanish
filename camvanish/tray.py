"""Ícone perto do relógio: trocar efeito, capturar fundo, abrir a página da versão nova e sair."""
import queue

from PIL import Image, ImageDraw

try:
    import pystray
except Exception:  # sem pystray (ou sem bandeja): o app funciona igual, só sem o ícone
    pystray = None


def _icon_image(size=64):
    """Ícone do app (bandeja e .exe): câmera azul com a lente vazia."""
    k = size / 64
    box = lambda *v: tuple(round(x * k) for x in v)
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(box(4, 14, 60, 54), round(10 * k), fill=(70, 190, 255, 255))  # corpo da câmera
    d.ellipse(box(20, 20, 44, 44), fill=(24, 26, 30, 255))
    d.ellipse(box(26, 26, 38, 38), outline=(255, 255, 255, 200), width=max(1, round(2 * k)))  # lente "sumindo"
    return img


class Tray:
    """Os cliques no menu viram comandos numa fila que o loop do vídeo lê (o OpenCV só aceita a thread principal)."""

    def __init__(self, effects, get_effect, update=None):
        self.commands = queue.Queue()
        self._icon = None
        if pystray is None:
            return
        items = [pystray.MenuItem(name, self._send(("effect", key)), radio=True,
                                  checked=lambda item, k=key: get_effect() == k) for key, name in effects]
        items += [pystray.Menu.SEPARATOR,
                  pystray.MenuItem("Capturar o fundo de novo", self._send(("background",))),
                  pystray.MenuItem("Ajuda (gestos e teclas)", self._send(("help",))),
                  pystray.MenuItem("Baixar versão nova", self._send(("update",)),
                                   visible=lambda item: bool(update and update.result)),
                  pystray.MenuItem("Sair", self._send(("quit",)))]
        try:
            self._icon = pystray.Icon("CamVanish", _icon_image(), "Cam Vanish", pystray.Menu(*items))
            self._icon.run_detached()
        except Exception:
            self._icon = None

    def _send(self, cmd):
        return lambda icon, item: self.commands.put(cmd)

    def notify(self, text):
        if self._icon:
            try:
                self._icon.notify(text, "Cam Vanish")
            except Exception:
                pass

    def poll(self):
        try:
            return self.commands.get_nowait()
        except queue.Empty:
            return None

    def close(self):
        if self._icon:
            self._icon.stop()
