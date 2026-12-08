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
- [Python 3.13](https://www.python.org/downloads/)
- [OBS Studio](https://obsproject.com/) instalado. É dele a "OBS Virtual Camera". O OBS não precisa estar aberto.

## Baixar pronto (sem instalar Python)

1. Instale o [OBS Studio](https://obsproject.com/) (é dele a câmera virtual; não precisa deixar aberto).
2. Baixe o `CamVanish-windows.zip` da [última versão](https://github.com/Vasconcelos39/Cam-Vanish/releases/latest).
3. Descompacte numa pasta e dê dois cliques em `CamVanish.exe`.

A janela preta que abre junto mostra os avisos do app (qual câmera foi escolhida, erros). Os modelos de IA já
vêm dentro do zip. Pra gerar o zip de novo a partir do código: `build.bat`.

## Como usar (pelo código)

Dê dois cliques no `rodar.bat`. Na primeira vez ele instala tudo e baixa os modelos de IA (~8 MB).

1. Se o PC tiver mais de uma câmera, aparece cada uma ao vivo com o nome: clique nela, use **← →** e
   **Enter**, ou aperte o **número**. O app lembra a última escolhida (já vem destacada: é só dar Enter).
   (A "OBS Virtual Camera" fica escondida, porque é a saída do próprio app.)
2. Quando aparecer a contagem **3, 2, 1**, saia da frente da câmera. O app fotografa o fundo vazio.
3. Volte e faça o gesto do efeito (tabela acima), segurando por meio segundo. Você some. `M` troca o efeito.
4. Faça o gesto de novo (ou aperte **R**) pra voltar.
5. No Discord/Zoom, escolha a câmera **OBS Virtual Camera**.

| Tecla | Ação |
|---|---|
| `ESPAÇO` | Capturar o fundo de novo (se você mudou algo de lugar ou a luz mudou) |
| `V` | Sumir/voltar sem gesto (qualquer efeito) |
| `R` | Reaparecer |
| `M` | Trocar efeito |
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
