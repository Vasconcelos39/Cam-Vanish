# Cam Vanish

Some da webcam com um gesto. O vídeo sai pela câmera virtual do OBS, então dá pra usar no Discord, Zoom, Meet etc.

Roda tudo local, nada é gravado nem enviado.

Baseado na ideia do [VanishCam](https://github.com/Nicovic17/vanish_webcam), código escrito do zero. Licença MIT.

## Instalação

1. Instale o [OBS Studio](https://obsproject.com/) (não precisa deixar aberto).
2. Baixe o `CamVanish-Setup.exe` na [última release](https://github.com/Vasconcelos39/Cam-Vanish/releases/latest) e instale.

Tem também o `CamVanish-windows.zip` se não quiser instalar.

## Efeitos

| Efeito | Gesto |
|---|---|
| Vanish | V com os dedos |
| Partículas | V com os dedos |
| Naruto | palmas juntas |
| Goku | indicador e médio colados na testa por 1 s |
| Itachi | as duas mãos encostadas na frente do peito |

Pra voltar: V, o mesmo gesto, ou `R`.

## Uso

1. Escolha a câmera e o efeito.
2. Na contagem, saia da frente da câmera pra ele capturar o fundo.
3. Volte e faça o gesto.
4. No Discord/Zoom, selecione **OBS Virtual Camera**.

Se mudar de lugar ou mexer muito na câmera, aperte `ESPAÇO` pra capturar o fundo de novo.

## Teclas

| Tecla | |
|---|---|
| `1`–`5`, `M` | trocar efeito |
| `V` / `R` | sumir / voltar sem gesto |
| `ESPAÇO` | capturar o fundo |
| `+` / `-` | tempo do gesto do Goku |
| `H` | ajuda |
| `F` | tela cheia |
| `Q`, `ESC` | sair |

## Rodando pelo código

Precisa de Python 3.13. Rode `rodar.bat`.

Opções: `--camera N`, `--mode vanish|particles|naruto|goku|itachi`, `--mute`, `--no-virtual`, `--debug`.

Testes: `.venv\Scripts\python -m pytest`. Build do instalador: `build.bat` (precisa do Inno Setup 6).

## Licença

MIT
