# Cam Vanish — Design da Fase 1

Data: 2026-12-04 · Status: aprovado pelo Pedro

## Intenção / porquê

Recriar, para uso pessoal e para aprender, um app de webcam que faz a pessoa
"sumir" no vídeo com efeitos, com saída em câmera virtual para usar em chamadas
(Discord, Zoom, Meet). Inspirado na *funcionalidade* do VanishCam
(Nicovic17/vanish_webcam), cujo executável passou a ser pago. **Todo o código é
escrito do zero** — estudamos a técnica, não copiamos arquivos. Licença MIT.

A Fase 1 entrega o núcleo + 2 efeitos. A arquitetura já prevê os 5 efeitos
(Vanish, Partículas, Naruto, Goku, Itachi); os 3 restantes entram em fases
futuras sem reescrever o núcleo.

## Objetivos (Fase 1)

- Capturar a webcam e mostrar uma janela de preview limpa (só vídeo).
- Capturar o fundo vazio (tecla SPACE, com contagem regressiva para a pessoa sair).
- Segmentar a pessoa por IA (MediaPipe, modelo de selfie segmentation).
- Detectar o gesto "V" (indicador + médio levantados, anelar + mindinho
  abaixados) via MediaPipe Hand Landmarker para disparar o efeito.
- **Efeito Vanish:** dissolve de baixo para cima com ruído (~3,5 s), revelando o fundo.
- **Efeito Partículas:** silhueta quebra em fragmentos coloridos que deslizam
  para o lado e somem (~2 s).
- Depois de sumir, a pessoa fica invisível até apertar R (ou repetir o V).
- Teclas: SPACE (novo fundo), V (dispara manual), R (reaparece), M (troca
  modo), Q/ESC (sai).
- Saída em câmera virtual via pyvirtualcam (backend OBS). Se a câmera virtual
  não estiver disponível, o app segue só com o preview e avisa no terminal.

## Não-objetivos (agora)

Naruto, Goku, Itachi; sons; empacotar .exe; qualquer licença/telemetria (nunca).

## Anti-objetivos

- Copiar código do projeto original.
- Borda tremida/feia na silhueta.
- Exigir configuração complicada para rodar.

## Abordagens consideradas

- **A — Máscara por IA + foto do fundo (escolhida).** Selfie segmentation dá a
  silhueta por frame; o fundo capturado é revelado através dela. Borda limpa,
  robusta a movimento e sombra; mais pesada, mas é o caminho natural para os
  efeitos futuros que já usam IA de mão/rosto.
- **B — Subtração de fundo pura.** Leve, mas borda ruidosa e sensível à luz.
- **C — Só segmentação, sem foto do fundo.** Mais simples, mas ao sumir aparece
  borrão/preto em vez do quarto real.

Pedro escolheu A.

## Arquitetura

Loop principal: lê frame → máscara da pessoa (IA) → detector de gesto →
máquina de estados (VISÍVEL → SUMINDO → INVISÍVEL → VOLTANDO → VISÍVEL) →
efeito ativo pinta o frame → preview + câmera virtual.

Cada efeito é um módulo independente com a mesma interface: recebe
(frame, máscara, fundo, progresso 0→1, direção) e devolve o frame final. Adicionar
um efeito novo = criar um módulo e registrá-lo.

A lógica de efeitos e da máquina de estados é pura (NumPy), testável sem câmera.

## Stack

Python (3.13 se as libs suportarem), OpenCV, MediaPipe (Tasks API, modelos
`.task`/`.tflite` baixados para `models/`), NumPy, pyvirtualcam, pytest.

## Repo

`Vasconcelos39/Cam-Vanish`, público, MIT. Commits com coautor Claude.

## Decisões deixadas para o build

Aparência fina das animações (padrão de ruído, cor/tamanho/quantidade das
partículas), nomes de arquivos, parâmetros de linha de comando, suavização da
máscara.
