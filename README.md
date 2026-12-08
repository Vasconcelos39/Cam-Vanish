# Cam Vanish

Suma da webcam fazendo **V** com os dedos. O vídeo sai numa câmera virtual,
então funciona no Discord, Zoom, Meet e no que mais aceitar webcam.

Tudo roda no teu PC: nada é gravado nem enviado pra lugar nenhum.

Inspirado na *ideia* do [VanishCam](https://github.com/Nicovic17/vanish_webcam).
O código daqui foi escrito do zero e é livre (MIT).

## Efeitos

| Efeito | O que acontece |
|---|---|
| **Vanish** | Você fica transparente de cima pra baixo, com a imagem ondulando na borda como um manto de invisibilidade (~3 s) |
| **Partículas** | Você vira poeira que o vento leva pra direita (~2,5 s) |
| **Naruto** | Nuvem de fumaça e, quando ela some, sobrou um tronco no seu lugar (~2 s) |
| **Goku** | Teletransporte: você vira luz, é espremido numa coluna brilhante e some entre linhas de velocidade (~1 s) |
| **Itachi** | Você se desfaz em corvos, a sala fica vermelha como tinta e o Sharingan aparece no alto. Na volta, os corvos remontam você (~3,5 s) |

Naruto, Goku e Itachi têm som (`--mute` desliga).

| Efeito | Gesto |
|---|---|
| Vanish, Partículas | **V** com o indicador e o médio afastados |
| Naruto | **Palmas juntas** na frente do corpo, as duas mãos à vista |
| Goku | **Indicador e médio colados encostados na testa** por 1 segundo (o rosto precisa aparecer na câmera; `+` e `-` mudam esse tempo) |
| Itachi | **As duas mãos se encostando na frente do peito**, abaixo do queixo |

## Precisa de

- Windows com webcam
- [Python 3.13](https://www.python.org/downloads/) (só se for rodar pelo código)
- [OBS Studio](https://obsproject.com/) instalado. É dele a "OBS Virtual Camera". O OBS não precisa estar aberto.

## Baixar pronto (sem instalar Python)

1. Instale o [OBS Studio](https://obsproject.com/) (é dele a câmera virtual; não precisa deixar aberto).
2. Baixe o `CamVanish-Setup.exe` da [última versão](https://github.com/Vasconcelos39/Cam-Vanish/releases/latest)
   e instale (não pede senha de administrador). O Cam Vanish aparece no menu Iniciar.

Prefere sem instalar? Baixe o `CamVanish-windows.zip`, descompacte e abra o `CamVanish.exe`.

O app abre sem janela de console. Enquanto ele roda, tem um ícone perto do relógio pra trocar efeito,
capturar o fundo e sair. Quando sair versão nova, ele avisa (tecla `U` abre a página de download).
Erros vão pra `%LOCALAPPDATA%\CamVanish\log.txt`. Pra gerar instalador e zip a partir do código: `build.bat`
(o instalador precisa do [Inno Setup 6](https://jrsoftware.org/isinfo.php)).

## Como usar (pelo código)

Dê dois cliques no `rodar.bat`. Na primeira vez ele instala tudo e baixa os modelos de IA (~8 MB).

1. Se o PC tiver mais de uma câmera, aparece cada uma ao vivo com o nome: clique nela, use **← →** e
   **Enter**, ou aperte o **número**. O app lembra a última escolhida (já vem destacada: é só dar Enter).
   (A "OBS Virtual Camera" fica escondida, porque é a saída do próprio app.)
2. Escolha o efeito (clique, **← →** e **Enter**, ou o número). Depois dá pra trocar com `1`–`5` ou `M`.
3. Quando aparecer a contagem **3, 2, 1**, saia da frente da câmera. O app fotografa o fundo vazio.
4. Volte e faça o gesto do efeito (tabela acima). No preview, um anel vai enchendo enquanto você segura:
   quando completa, você some.
5. Pra voltar, faça **V** (vale pra qualquer efeito) ou repita o gesto do efeito, ou aperte **R**.
6. No Discord/Zoom, escolha a câmera **OBS Virtual Camera**. A bolinha no canto do preview diz se ela
   está recebendo imagem (verde) ou não (vermelha).

Mexeu um pouco na câmera? O fundo guardado acompanha sozinho. Mudou de sala ou virou a câmera?
O app avisa pra capturar o fundo de novo (`ESPAÇO`).

Anel, bolinha, avisos e ajuda aparecem **só no preview**: a câmera virtual recebe só o vídeo.

| Tecla | Ação |
|---|---|
| `ESPAÇO` | Capturar o fundo de novo (se você mudou algo de lugar ou a luz mudou) |
| `V` | Sumir/voltar sem gesto (qualquer efeito) |
| `R` | Reaparecer |
| `1`–`5` / `M` | Trocar efeito |
| `H` | Ajuda: gestos e teclas na tela |
| `U` | Abrir a página da versão nova (quando o app avisar) |
| `+` / `-` | No Goku: tempo segurando o gesto (fica salvo) |
| `F` | Tela cheia no preview |
| `Q` / `ESC` | Sair |

Opções: `rodar.bat --camera 1` (usa a câmera 1 direto, sem a tela de escolha; o número aparece no terminal depois que você escolhe), `--mode particles`, `--mode naruto`, `--mode goku` ou `--mode itachi`,
`--goku-hold 0.5` (segundos segurando o gesto do Goku), `--mute` (sem som),
`--width 1280 --height 720 --fps 30`, `--no-virtual` (só o preview), `--debug` (mostra no preview
os pontos da mão, a área da testa e as medidas de cada dedo, e grava tudo em `debug/gestos-*.jsonl`;
use quando um gesto não disparar).

**Dica:** o efeito fica melhor com a câmera parada. Quando a câmera reajusta a luz
(por exemplo quando você volta pra frente dela), o app vai atualizando o fundo sozinho
em ~2–3 s. Se a câmera se mexer, aperte ESPAÇO pra capturar o fundo de novo.

## Desenvolvimento

```
.venv\Scripts\python -m pytest
```

Cada efeito é um módulo em `camvanish/effects/` com `render(frame, mascara, fundo, t)`
(`t` vai de 0 = você inteiro a 1 = sumido), `DURATION`, `GESTURE` (função que recebe as
mãos detectadas) e, se precisar lembrar algo entre frames, `start()`. Pra criar um
efeito novo, escreva o módulo e registre em `camvanish/effects/__init__.py`.

## Licença

MIT
