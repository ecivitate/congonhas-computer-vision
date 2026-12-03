# Congonhas: companhias, vagas e eventos com visão computacional

Trabalho final de Visão Computacional (UFG, prof. Gustavo Teodoro Laureano).

A câmera 2 da live do Aeroporto de Congonhas (canal Golf Oscar Romeo Aviação) mostra
o píer com 8 vagas de avião. A partir dos vídeos gravados da live, o projeto:

1. reconhece a companhia aérea pela cauda (GOL, LATAM, AZUL ou outra);
2. diz se cada vaga está ocupada e por qual companhia, a cada 10 s;
3. transforma isso em eventos de **chegada** e **saída**, com horário e companhia;
4. conta chegadas e saídas por companhia no período gravado;
5. compara tudo com anotações feitas à mão;
6. mostra o resultado num vídeo acelerado, com a vista de cima das vagas;
7. descreve qualquer vídeo novo da mesma câmera: horas ocupadas por vaga e por companhia.

A disciplina pede técnicas clássicas implementadas passo a passo. Por isso há dois
caminhos lado a lado:

- **Base (deep learning, complementar):** uma CNN pequena treinada do zero e um
  YOLO26s com ajuste fino, que classificam as caudas a partir das caixas anotadas.
- **Parte clássica (principal):** cor HSV, retroprojeção de histograma, morfologia,
  componentes conexos, correlação de fase, k vizinhos mais próximos, filtros no
  tempo e homografia, todos implementados com NumPy e conferidos contra o OpenCV.

## Sumário

1. [Como tudo se encaixa](#1-como-tudo-se-encaixa)
2. [Instalação](#2-instalação)
3. [Dados](#3-dados)
4. [Estrutura do repositório](#4-estrutura-do-repositório)
5. [Base: dataset, CNN e YOLO](#5-base-dataset-cnn-e-yolo)
6. [Biblioteca clássica: `cv/` e registro entre vídeos](#6-biblioteca-clássica-cv-e-registro-entre-vídeos)
7. [Vagas e ocupação](#7-vagas-e-ocupação)
8. [Companhia pela cor: HSV + k-NN](#8-companhia-pela-cor-hsv--k-nn)
9. [Eventos de chegada e saída](#9-eventos-de-chegada-e-saída)
10. [Gabarito e avaliação dos eventos](#10-gabarito-e-avaliação-dos-eventos)
11. [Vista de cima (homografia)](#11-vista-de-cima-homografia)
12. [Vídeo da apresentação (`app.py`)](#12-vídeo-da-apresentação-apppy)
13. [Relatório de um vídeo novo (`descrever_video.py`)](#13-relatório-de-um-vídeo-novo-descrever_videopy)
14. [Resultados](#14-resultados)
15. [Limitações](#15-limitações)
16. [Testes](#16-testes)
17. [Rodar tudo do zero](#17-rodar-tudo-do-zero)
18. [Equipe e uso de IA](#18-equipe-e-uso-de-ia)

---

## 1. Como tudo se encaixa

```mermaid
flowchart TD
    V[Vídeo da live] --> R[Registro entre vídeos<br/>correlação de fase]
    R --> D[Detector de caudas<br/>cor + morfologia + componentes]
    D --> A[Vaga de cada cauda<br/>âncoras]
    D --> K[Companhia da cauda<br/>histograma HSV + k-NN]
    A --> O[O que foi visto<br/>a cada 10 s]
    K --> O
    O --> F[Filtros no tempo<br/>mediana + histerese]
    F --> E[Chegadas e saídas<br/>por companhia]
    G[Anotação manual<br/>das ocupações] --> C[Comparação]
    E --> C
    E --> APP[Vídeo com vista de cima]
    E --> REL[Relatório de horas<br/>por vaga e companhia]
    H[Homografia<br/>câmera → satélite] --> APP
```

Todos os comandos são rodados **na raiz do repositório**, no formato
`python -m pasta.modulo`. Os vídeos podem ser indicados por um pedaço do nome:
`30-07`, `14-08`, `15-08` ou `video1BQ`.

## 2. Instalação

Testado com Python 3.10 no Windows (CPU) e no Linux.

```powershell
# no Windows, um caminho curto evita o erro "path too long" do pip
python -m venv C:\venvs\congonhas
C:\venvs\congonhas\Scripts\activate
pip install -r requirements.txt

# o grad-cam instala o opencv-python-headless, que tira as janelas do cv2
pip uninstall -y opencv-python-headless
pip install --force-reinstall --no-deps opencv-python
```

Observações:

- O OCR do relógio (`scripts/extract_time_frames.py`) usa o `pytesseract`, que precisa do
  [Tesseract](https://github.com/tesseract-ocr/tesseract) instalado. Os outros scripts não precisam.
- Se a Ultralytics tiver um `runs_dir` global configurado (`yolo settings`), os resultados
  de treino e validação podem ir parar nessa pasta. Passe `project=` com o caminho absoluto
  de `experiments/` para garantir que fiquem no repositório.
- O `cv2.imread` falha com acentos no caminho no Windows (ex.: "Ciência da Computação").
  Por isso o código lê e grava imagens com `cv/video.py` (`ler_imagem`, `salvar_imagem`).

## 3. Dados

Os dados ficam fora do git (pasta `data/`, cerca de 11 GB) e estão na
[pasta compartilhada do Google Drive](https://drive.google.com/drive/folders/1o8f8G6Z7aJ79opFzzfxg05LtxzdFOML7).
Depois de baixar, a estrutura deve ser:

```
data/
├── raw_videos/                  vídeos de ~12 h, 1280x720, 30 fps
│   ├── YTDown.com_YouTube_30-07-26-CGH-2-...UsGtINOvt7I_002_720p.mp4
│   ├── YTDown.com_YouTube_14-08-26-CGH-2-...6nJ0LWZ04J8_002_720p.mp4
│   ├── YTDown.com_YouTube_15-08-26-CGH-2-...3_8LqoDrFw_002_720p.mp4
│   └── video1BQ.mp4
├── dataset_v1/
│   ├── congonhas2COCO/
│   │   ├── annotations/instances_Train.json   caixas das caudas (COCO)
│   │   ├── images/Train/                      quadros anotados
│   │   ├── crops_pad-5/{train,val,test}/<classe>/   recortes das caudas (caixa encolhida 5%)
│   │   ├── crops_pad0/  e  crops_pad10/             mesmos recortes com outras margens
│   └── congonhas2YOLO/                         mesmas anotações no formato do YOLO (train_yolo.py)
└── metadata/
    ├── images_v1.csv    um quadro anotado por linha: vídeo, split, tempo, hora do relógio (OCR), dia/noite
    ├── crops_v1.csv     uma cauda por linha: caixa, classe, split
    └── frames.csv       quadros extraídos para anotar
```

Os pesos do YOLO (`experiments/yolo_001_baseline3/weights/`, `yolo26s.pt`) também não vão
para o git e vêm do Drive.

**Divisão por vídeo** (nenhum vídeo aparece em dois conjuntos):

| Conjunto | Vídeos |
|---|---|
| treino | 30/07, 15/08, 17/08 e três gravações "SBSP-LIVE" |
| validação | 14/08 |
| teste | video1BQ |

Dos vídeos de 12 h, temos os de 30/07, 14/08, 15/08 e o video1BQ. As horas do relógio
da live (lidas pelo OCR) são:

| Vídeo | Duração | Relógio |
|---|---|---|
| 30/07 | 11:36:42 | 12:24 → 00:01 |
| 14/08 | 11:33:20 | 12:28 → 00:01 |
| 15/08 | 11:37:16 | 12:24 → 00:01 |
| video1BQ | 11:50:20 | 08:26 → 20:16 |

## 4. Estrutura do repositório

```
├── scripts/            preparação do dataset e OCR do relógio (base)
├── models/             CNN da base (baseline.py; os outros dois arquivos são esboços vazios)
├── train.py            treina a CNN
├── evaluate.py         avalia a CNN no teste
├── gradcam.py          mapas Grad-CAM da CNN
├── train_yolo.py       ajuste fino do YOLO26s
├── predict_yolo.py     YOLO sobre o video1BQ, numa janela
├── historico/          scripts antigos e imagens de depuração do OCR
│
├── cv/                 biblioteca clássica: filtros, morfologia, componentes conexos, vídeo
├── geometria/          registro entre vídeos, homografia, vista de cima
├── vagas/              regiões, anotação, detector, âncoras, eventos, overlays, relatório
├── classificacao/      companhia por histograma HSV + k-NN
├── app.py              vídeo da apresentação
├── descrever_video.py  relatório de ocupação de um vídeo novo (horas por vaga e companhia)
├── tests/              testes (comparação com o OpenCV e dados sintéticos)
│
├── config/             configuração e modelos pequenos (regiões, âncoras, parâmetros, k-NN)
├── anotacoes/          gabarito manual de ocupação das vagas
└── experiments/        saídas: métricas, figuras, previsões
```

---

## 5. Base: dataset, CNN e YOLO

Esta parte já existia antes da parte clássica. Ela fornece o dataset anotado, que a parte
clássica também usa para treinar e avaliar.

| Arquivo | O que faz | Como rodar | Saída |
|---|---|---|---|
| `scripts/extract_frames.py` | Extrai quadros dos vídeos para anotar, a cada ~30 min com variação aleatória | `python scripts/extract_frames.py --input data/raw_videos` | `data/frames_to_annotate/`, `data/metadata/frames.csv` |
| `scripts/extract_time_frames.py` | Lê o relógio da live (canto inferior esquerdo) por OCR e corrige leituras ruins por consenso entre quadros vizinhos | `python scripts/extract_time_frames.py` | reescreve `data/metadata/images_v1.csv` com a hora do relógio |
| `scripts/debug_ocr.py` | Mostra cada etapa do OCR num quadro | `python scripts/debug_ocr.py` | imagens de depuração |
| `scripts/prepare_dataset.py` | Lê as anotações COCO e gera os recortes de cada cauda por classe, com a divisão por vídeo (`SPLIT_BY_VIDEO`) e a margem `CROP_PADDING` | `python scripts/prepare_dataset.py` | `crops_pad-5/`, `images_v1.csv`, `crops_v1.csv` |
| `models/baseline.py` | `BaselineCNN`: 3 camadas convolucionais, cerca de 24 mil parâmetros | (usado pelos scripts abaixo) | |
| `train.py` | Treina a CNN nos recortes 128×128, 30 épocas, Adam (lr 0,001), lotes de 32 | `python train.py` | `experiments/cnn_003_baseline/baseline_model.pt` |
| `evaluate.py` | Avalia a CNN no teste | `python evaluate.py` | relatório e matriz de confusão na tela; `experiments/cnn_003_baseline/test_predictions.csv` |
| `gradcam.py` | Grad-CAM: onde a CNN "olha" na cauda | `python gradcam.py` | `gradcam_grid.png` |
| `train_yolo.py` | Ajuste fino do YOLO26s (50 épocas, imagem 960, lote 8) | `python train_yolo.py` | `experiments/yolo_001_baseline*/` |
| `predict_yolo.py` | Roda o YOLO no video1BQ (1 quadro a cada 5, confiança ≥ 0,25) numa janela | `python predict_yolo.py` | janela na tela |

Resultados no teste (video1BQ):

| Modelo | Resultado |
|---|---|
| CNN (cnn_001 / 002 / 003) | acurácia 94,7% / 96,6% / 97,3% |
| YOLO26s | precisão 0,989, revocação 0,938, mAP50 0,99, mAP50-95 0,85 |

---

## 6. Biblioteca clássica: `cv/` e registro entre vídeos

Funções implementadas com NumPy, usadas pelo resto do projeto. Os testes em `tests/`
comparam cada uma com a equivalente do OpenCV.

### `cv/filtros.py`

| Função | O que é |
|---|---|
| `bgr_para_cinza`, `bgr_para_hsv` | Conversão de cor (HSV na convenção do OpenCV: matiz 0–180) |
| `correlacao2d`, `convolucao2d` | Correlação e convolução 2D com borda espelhada |
| `kernel_gaussiano_1d`, `suavizar_gaussiano` | Suavização gaussiana separável |
| `sobel`, `magnitude_gradiente`, `densidade_bordas` | Gradiente de Sobel |
| `histograma`, `limiar_otsu` | Histograma e limiar de Otsu |
| `dilatar`, `erodir`, `abrir`, `fechar` | Morfologia com elemento quadrado, separável (linha e depois coluna) |

### `cv/componentes.py`

`rotular(binaria)` encontra os componentes conexos (vizinhança 8) em duas passadas:
primeiro acha os trechos contínuos de cada linha, depois une os trechos que se tocam
entre linhas vizinhas com union-find (com compressão de caminho). `estatisticas()` dá
área, caixa, centroide e a base (centro de baixo) de cada componente. O resultado é
idêntico ao `cv2.connectedComponentsWithStats`.

### `cv/video.py`

`LeitorVideo` abre um vídeo e devolve o quadro de qualquer instante (`quadro_em(segundos)`).
`ler_imagem` e `salvar_imagem` funcionam com acentos no caminho. `hms_para_segundos` e
`segundos_para_hms` convertem tempos.

### `geometria/registro.py`: os vídeos não têm o mesmo enquadramento

As vagas foram desenhadas uma vez, num quadro do 30/07. Nos outros vídeos a câmera está
um pouco deslocada: no video1BQ (e nas gravações "SBSP-LIVE"), cerca de 70 px para cima.
O deslocamento é medido por **correlação de fase** (teorema do deslocamento de Fourier):
o espectro cruzado normalizado de dois quadros tem um pico na posição do deslocamento,
refinado com precisão de subpixel. A medida usa só áreas estáticas (prédios), sem os
overlays da live, e um quadro de dia.

| Vídeo | Deslocamento (x, y) em relação ao 30/07 |
|---|---|
| 14/08 | (2,0, 1,7) px |
| 15/08 | (1,6, 1,1) px |
| video1BQ | (2,5, −70,0) px |

Medindo em blocos espalhados pela imagem, o deslocamento é o mesmo em todo o quadro
(é uma translação pura). Não é preciso rodar nada: o deslocamento é calculado na primeira
vez que um vídeo é aberto e guardado em `config/deslocamentos.json`
(`config/deslocamentos_anotados.json` guarda o mesmo para os quadros anotados).

---

## 7. Vagas e ocupação

### 7.1 Regiões das vagas: `vagas/regioes.py` e `vagas/definir_regioes.py`

Ferramenta de clicar para marcar, num quadro de referência, os polígonos das 8 vagas
(V1 é a mais próxima da câmera), os overlays fixos da live (QR code, barra de meta,
logotipo, faixa de baixo) e áreas estáticas (prédios, usadas no registro).

```powershell
python -m vagas.definir_regioes --video 30-07 --tempo 01:00:00
```

| Tecla | Ação |
|---|---|
| clique esquerdo | adiciona um ponto |
| clique direito ou Enter | fecha o polígono |
| 1 / 2 / 3 | modo vagas / overlays / áreas estáticas |
| z | desfaz o último ponto |
| x | apaga o polígono embaixo do mouse |
| a / d, j / l | volta ou avança 1 min / 10 min |
| c | mostra os centros das caudas anotadas |
| s | salva |
| q ou Esc | sai (mudança não salva vai para `config/regioes_rascunho.json`) |

**Saída:** `config/regioes.json` (polígonos) e `config/referencia.png` (o quadro de
referência, 30/07 à 1 h de vídeo).

### 7.2 Caudas anotadas na referência: `vagas/dados_anotados.py`

Biblioteca que carrega as caixas anotadas e as leva para as coordenadas da referência,
descontando o deslocamento de cada vídeo. Usada pelos módulos abaixo.

### 7.3 Âncoras: `vagas/ancoras.py`

Os polígonos de vagas vizinhas se sobrepõem, porque a cauda de um mesmo avião aparece em
posições diferentes conforme o modelo do avião e onde ele parou: a base varia até 44 px
na diagonal da fila de vagas, quase a distância entre duas vagas. Por isso a vaga de
uma cauda é decidida assim:

1. o polígono diz em quais vagas a cauda **pode** estar (pelo centro da cauda);
2. entre essas, fica a vaga cuja **âncora** está mais perto da base da cauda;
3. cada vaga recebe no máximo uma cauda (os pares mais próximos primeiro).

A âncora é a mediana das bases das caudas anotadas nos vídeos de treino.

```powershell
python -m vagas.ancoras
```

**Saída:** `config/ancoras.json` e a figura `experiments/vagas/bases_das_caudas.png`.

| Vaga | V1 | V2 | V3 | V4 | V5 | V6 | V7 | V8 |
|---|---|---|---|---|---|---|---|---|
| âncora (x, y) | 272, 539 | 392, 491 | 483, 457 | 556, 430 | 629, 405 | 707, 375 | 743, 362 | 804, 343 |
| variação (90%) | 5 px | 19 px | 44 px | 31 px | 38 px | 13 px | 10 px | 7 px |

### 7.4 Detector de caudas: `vagas/ocupacao.py`

Em cada quadro:

1. **Cor → probabilidade de cauda.** Retroprojeção de histograma (Swain e Ballard): cada
   pixel recebe P(cauda | matiz, saturação) de uma tabela 30×32, aprendida nos quadros de
   treino com P = H_cauda / (H_cauda + H_fundo).
2. **Limiar:** pixels com P ≥ 0,8 e brilho ≥ 30, dentro da região das vagas.
3. **Morfologia:** abertura 3×3 (tira pontinhos) e fechamento 7×7 (junta partes da cauda).
4. **Componentes conexos:** cada mancha é uma candidata a cauda.
5. **Filtros:** área ≥ 40 px e altura ≥ 0,3 × a altura esperada de uma cauda naquela
   profundidade. A altura esperada é uma reta ajustada nos dados:
   h = 0,241 · y − 46,9 (y = linha da base, na referência).
6. **Vaga:** pelas âncoras (seção 7.3).

```powershell
python -m vagas.ocupacao treinar   # aprende a tabela de cor e a reta da altura (quadros de treino)
python -m vagas.ocupacao ajustar   # escolhe limiar e altura mínima pelo F1 na validação
python -m vagas.ocupacao avaliar   # resultado em treino, validação e teste
```

| Comando | Saída |
|---|---|
| `treinar` | `config/modelo_cor.npz`; `experiments/ocupacao/modelo_cor_HxS.png` (a tabela, em cores) |
| `ajustar` | tabela de F1 na tela; `config/parametros_ocupacao.json` (limiar 0,8, fração da altura 0,3) |
| `avaliar` | métricas na tela; `experiments/ocupacao/quadros_<split>.csv` (uma linha por quadro); `exemplo_test_*.jpg` |

Como `avaliar` mede:

- **Caudas:** uma detecção está certa se o centro dela cai numa caixa anotada (±4 px).
- **Vagas:** para cada quadro e vaga, compara "ocupada ou vazia" entre a detecção e as
  caixas anotadas. A vaga das caixas anotadas também é decidida pelas âncoras, então essa
  medida não confere a identidade da vaga; quem confere é o gabarito dos eventos (seção 10).

---

## 8. Companhia pela cor: HSV + k-NN

`classificacao/hsv_knn.py`

- **Característica:** histograma de cor de cada recorte de cauda, contando só os pixels
  coloridos (saturação ≥ 40 e brilho ≥ 30), com 18 faixas de matiz × 3 de saturação ×
  3 de brilho = 162 números, somando 1. Fuselagem branca, céu e asfalto ficam de fora.
- **"Treino":** o k-NN não ajusta pesos; ele guarda os 1.511 vetores dos recortes de treino
  (GOL 662, LATAM 670, AZUL 135, outras 44). São os mesmos recortes (`crops_pad-5`) e a
  mesma divisão da CNN, então os números são comparáveis.
- **Classificação:** distância de Hellinger até todos os exemplos, voto dos k = 5 mais
  próximos e, em caso de empate, a classe do mais próximo.
- **Único ajuste:** o k, escolhido entre 1, 3, 5, 7, 9 e 15 pela acurácia na validação.

```powershell
python -m classificacao.hsv_knn
```

**Saída:** acurácia por k na validação, matrizes de confusão de validação e teste
(geral, por classe e dia/noite), `config/hsv_knn.npz` (os vetores, rótulos e k) e
`experiments/hsv_knn/previsoes_teste.csv` (uma linha por recorte de teste).

Nos eventos, a cauda não vem de uma caixa anotada, e sim da mancha que o detector achou.
`python -m vagas.eventos --ajustar-recorte` (seção 9) mede o acerto nessas manchas e
escolhe a margem do recorte; ficou o recorte da própria mancha, sem margem.

---

## 9. Eventos de chegada e saída

`vagas/eventos.py`

### 9.1 O que acontece

1. **Amostragem:** um quadro a cada 10 s.
2. **Observação:** em cada quadro, o detector (seção 7) acha as caudas e a vaga de cada
   uma, e o k-NN (seção 8) dá a companhia. Para cada vaga fica a companhia vista, nada, ou
   `encoberta` (escondida por um overlay; seção 9.4).
3. **Mediana móvel de 50 s** (5 amostras), vaga por vaga: cada amostra vira a maioria entre
   ela e 2 vizinhas de cada lado. Some a cauda que pisca por 1 ou 2 amostras.
4. **Histerese:** a vaga só muda de estado se a nova situação durar pelo menos **3 min**
   (chegada) ou **2 min** (saída). Um avião que passa taxiando na frente da vaga não vira
   chegada. O evento recebe o horário do **início** da situação, não o da confirmação.
5. **Companhia da ocupação:** voto da maioria das amostras dentro dela. Se a companhia
   muda de forma consistente no meio de uma ocupação (vários minutos de cada lado), ela é
   dividida em saída e chegada.

Exemplo real (video1BQ, vaga V3): o GOL parado é visto até 10:03, com uma piscada às
10:03:00 e às 10:03:10. A mediana apaga a piscada. A vaga fica 6 min vazia, então a saída
é confirmada às 10:05:00 e registrada às 10:03:10. O GOL seguinte aparece às 10:09:20 e
fica, então a chegada é confirmada às 10:12:10 e registrada às 10:09:20. Na anotação manual:
10:03:00 e 10:09:30.

A hora do relógio é o tempo do vídeo mais a diferença lida pelo OCR nos quadros anotados.

### 9.2 Como rodar

```powershell
# um trecho (2 h demoram ~2 min)
python -m vagas.eventos --video video1BQ --inicio 01:34:00 --fim 03:34:00

# o vídeo inteiro (~13 min por vídeo de 12 h)
python -m vagas.eventos --video 30-07

# refazer filtros, figuras e comparação sem ler o vídeo de novo
python -m vagas.eventos --video 30-07 --reusar

# todos os vídeos já processados: contagem por companhia
python -m vagas.eventos --resumo
```

| Opção | O que faz |
|---|---|
| `--video` | vídeo (pedaço do nome) |
| `--inicio`, `--fim` | trecho do vídeo (padrão: todo). Com `--reusar`, só recorta as saídas |
| `--passo` | segundos entre amostras (padrão 10) |
| `--reusar` | usa as observações já salvas |
| `--juntar` | junta o trecho às observações já salvas (para processar em pedaços) |
| `--ajustar` | testa outras durações dos filtros contra o gabarito do vídeo (use só no 30/07, que é de treino); só troca os parâmetros se alguma combinação for estritamente melhor |
| `--ajustar-recorte` | escolhe como classificar a mancha detectada (margem do recorte e exemplos do k-NN) pela validação |
| `--marcar-overlays` | marca nas observações salvas as amostras com overlay na tela (seção 9.4) |
| `--resumo` | tabela e figura com as chegadas por companhia de todos os vídeos processados |

### 9.3 Saídas (`experiments/eventos/`)

`<video>` é o nome curto: `30-07-26`, `14-08-26`, `15-08-26` ou `video1BQ`.

| Arquivo | Conteúdo |
|---|---|
| `observacoes_<video>.json` | o que foi visto em cada amostra, por vaga (a parte demorada; o `--reusar` lê daqui) |
| `ocupacao_<video>.csv` | uma linha por amostra: tempo do vídeo, hora do relógio e, para cada vaga, `V*_visto` (antes dos filtros) e `V*_filtrado` (depois) |
| `eventos_<video>.csv` | uma linha por avião estacionado: vaga, companhia, chegada e saída (relógio e vídeo) e os votos da companhia. "antes do início" e "depois do fim" marcam ocupações cortadas pelo começo ou fim do vídeo |
| `linha_do_tempo_<video>.png` | figura das ocupações de cada vaga ao longo do vídeo; os tracinhos são as amostras em que a cauda foi vista |
| `comparacao_<video>.png` | só onde há gabarito: para cada vaga, a linha do sistema e a da anotação |
| `avaliacao_<video>.json` | os números da comparação (seção 10) |
| `resumo_por_video.csv`, `.png` | chegadas e saídas por companhia em cada vídeo, com todas as vagas e só com V1–V5 |
| `ajuste_recorte.json` | resultado do `--ajustar-recorte` |

Parâmetros em `config/parametros_eventos.json`: mediana 50 s, confirmação de chegada
180 s e de saída 120 s, recorte sem margem, k-NN dos recortes anotados.

### 9.4 Overlays que aparecem e somem: `vagas/overlays.py`

No video1BQ, um banner (anúncio da maquete do A321neo da Azul) cobre a V1 por uns 30 s a
cada 5 min. Ele tem o desenho de um avião azul, e o classificador via "AZUL" na V1.
Uma máscara fixa deixaria a V1 cega o tempo todo, então cada quadro é comparado com um
modelo do banner por **correlação cruzada normalizada** (NCC) na posição dele: com o
banner na tela a NCC dá 1,00; sem ele, no máximo 0,19 nos 4 vídeos. Com NCC ≥ 0,6, as
vagas que ficam pelo menos metade embaixo dele viram `encoberta` naquela amostra: os
filtros mantêm o estado anterior e o voto da companhia ignora a amostra. O banner só
aparece no video1BQ.

```powershell
# cria o modelo de um overlay a partir de um quadro em que ele aparece
python -m vagas.overlays --video video1BQ --tempo 01:38:40 --nome banner_maquete_azul --retangulo 0 258 360 462

# marca as amostras de observações já salvas (só lê os quadros; dá para fazer em pedaços)
python -m vagas.eventos --video video1BQ --marcar-overlays
python -m vagas.eventos --video video1BQ --reusar
```

**Saída:** `config/overlays_dinamicos.json` e `config/overlay_banner_maquete_azul.png`.
As observações novas já saem com as amostras encobertas marcadas.

---

## 10. Gabarito e avaliação dos eventos

### 10.1 Anotação manual: `vagas/anotar_ocupacao.py`

Mostra um quadro a cada 30 s com os polígonos das vagas. Para cada vaga, marca-se a
companhia quando um avião termina de estacionar e "vazia" no primeiro quadro sem ele.

```powershell
python -m vagas.anotar_ocupacao --video video1BQ --inicio 01:34:00 --fim 03:34:00
```

| Tecla | Ação |
|---|---|
| 1 a 8 | escolhe a vaga |
| g, l, z, o, v | marca GOL, LATAM, AZUL, outra, vazia |
| x | apaga a marca deste quadro |
| a / d, j / k | volta ou avança 1 / 10 quadros |
| espaço | avança sozinho |
| s | salva; q salva e sai |

**Saída:** `anotacoes/ocupacao_<nome do vídeo>.json` (as marcas) e `.csv` (intervalos:
vaga, estado, início, fim).

Gabaritos feitos: **30/07, 13:00–15:00** (vídeo de treino; usado também para o
`--ajustar`) e **video1BQ, 10:00–12:00** (vídeo de teste; usado só para medir).

### 10.2 Como a comparação é feita

O `python -m vagas.eventos ... --reusar` compara sozinho quando existe o gabarito.

- **Eventos do gabarito:** vazia → companhia é chegada; companhia → vazia é saída; troca
  direta de companhia conta as duas no mesmo instante. A primeira marca de cada vaga é o
  estado inicial, não um evento.
- **Amostra a amostra:** acurácia de "ocupada ou vazia" antes e depois dos filtros, e
  acerto da companhia.
- **Casamento de eventos** (função `casar`): chegadas e saídas separadas; um evento do
  sistema casa com um do gabarito se for na mesma vaga e a diferença de horário for de até
  3 min. Os pares mais próximos são aceitos primeiro, e cada evento casa no máximo uma vez.
  - precisão = certos ÷ eventos do sistema; revocação = certos ÷ eventos do gabarito;
    F1 = média harmônica das duas;
  - erro de horário = média de |sistema − gabarito| nos pares certos.
- **Critérios mais folgados:** aceitando a vaga vizinha; e só pela companhia, em qualquer
  vaga (o que importa para contar chegadas por companhia).
- **Tabela por vaga:** o mesmo cálculo, uma vaga de cada vez.

Todos os pares certos ficaram com até 90 s de diferença, então qualquer tolerância entre
1,5 e 3 min dá os mesmos números.

---

## 11. Vista de cima (homografia)

**Estado:** o código está pronto; falta marcar os pontos no print de satélite
(Google Earth) com a ferramenta abaixo.

### `geometria/homografia.py`

- `estimar_homografia`: **DLT normalizado** (Hartley). Os pontos de cada imagem são
  centralizados e escalados; cada par dá duas equações nos 9 elementos de H; a solução é
  o vetor singular do menor valor singular (SVD).
- `erros_de_reprojecao` e `validacao_cruzada`: erro de cada par, com todos os pares ou
  deixando cada um de fora (acha par marcado errado).
- `transformar_imagem`: warp por mapeamento inverso com interpolação bilinear.
- `transladar`: ajusta H para um vídeo deslocado em relação à referência.

A homografia vale para pontos **no chão**. A cauda de um avião, a uns 10 m de altura,
cai em outro lugar.

### `geometria/marcar_vista.py`

```powershell
python -m geometria.marcar_vista --satelite "caminho\do\print.png"   # primeira vez
python -m geometria.marcar_vista                                       # continua
```

- **Modo 1 (pares):** clique um ponto no chão na câmera e o mesmo ponto no print.
  Bons pontos: cantos de faixas amarelas, pontas de linhas pintadas, canto do píer rente
  ao chão. De 6 a 12 pares espalhados. A partir de 4 pares aparece onde cada ponto da
  câmera cai no print e o erro de cada par.
- **Modo 2 (vagas):** contorne no print a área de cada vaga, de V1 a V8.
- Teclas: `1`/`2` modo, `z` desfaz, `x` apaga o que está embaixo do mouse, `w` mostra a
  câmera projetada na vista de cima, `s` salva, `h` ajuda, `q` sai. Se a janela não couber
  na tela, use `--altura 500`.

**Saída:** `config/satelite.png` (cópia do print) e `config/vista_cima.json` (pares, H,
erro médio e polígonos das vagas).

### `geometria/vista_cima.py`

Desenha a vista de cima: o print com cada vaga pintada pela cor da companhia que a ocupa
e, por baixo, o chão da câmera projetado pela homografia. Sem `config/vista_cima.json`,
desenha uma vista esquemática com as vagas lado a lado.

---

## 12. Vídeo da apresentação (`app.py`)

Gera um vídeo acelerado (um quadro a cada 10 s do original; a 10 quadros/s fica 100 vezes
mais rápido) com:

- a câmera com as vagas pintadas pela companhia e as caudas detectadas;
- a vista de cima (ou a esquemática);
- o relógio e os contadores de chegadas, saídas e vagas ocupadas por companhia.

Usa as observações salvas pelo `vagas/eventos.py` (rode ele antes no mesmo trecho).

```powershell
python app.py --video video1BQ --inicio 01:34:00 --fim 03:34:00
python app.py --video 30-07 --mostrar        # abre uma janela (espaço pausa, q para)
```

**Saída:** `experiments/app/<video>_<inicio>-<fim>.mp4` e 4 quadros `.jpg`. A pasta fica
fora do git (os vídeos são grandes e dá para gerar de novo).

---

## 13. Relatório de um vídeo novo (`descrever_video.py`)

Para um vídeo novo da mesma câmera, faz tudo de uma vez: alinha o vídeo à referência,
observa as vagas a cada 10 s, filtra, monta as ocupações e escreve um relatório com as horas
por vaga e por companhia. Um vídeo de 12 h leva uns 15 min em CPU.

```powershell
python descrever_video.py "D:\gravacoes\cgh_01-12.mp4"                          # vídeo inteiro
python descrever_video.py "D:\gravacoes\cgh_01-12.mp4" --inicio 01:00:00 --fim 05:00:00
python descrever_video.py "D:\gravacoes\cgh_01-12.mp4" --hora-inicial 12:24:10  # hora da live no 1º quadro
python descrever_video.py video1BQ --reusar     # usa as observações já salvas (não lê o vídeo)
python descrever_video.py --todos               # os 4 vídeos já processados, mais um resumo
```

O vídeo pode ser um caminho ou um pedaço do nome de um vídeo de `data/raw_videos/`. Com um
vídeo que nunca viu, o script:

1. **Confere o tamanho:** as vagas foram marcadas em 1280×720; com outro tamanho, ele para e
   mostra o comando do ffmpeg para converter.
2. **Alinha:** mede o deslocamento em relação à referência por correlação de fase (seção 6)
   e guarda em `config/deslocamentos.json`. Confiança abaixo de 0,1 vira um aviso no
   relatório.
3. **Observa, filtra e monta as ocupações** como o `vagas/eventos.py` (seção 9), com os
   parâmetros de `config/parametros_eventos.json`.
4. **Acha a hora do relógio,** nesta ordem: `--hora-inicial`; a leitura do OCR do dataset
   (`data/metadata/images_v1.csv`); o OCR do relógio da live em 9 quadros do trecho
   (`vagas/relogio.py`, mesma região do `scripts/extract_time_frames.py`; vale a hora com
   que pelo menos 3 leituras concordam); e, por último, o tempo do vídeo. `--sem-ocr` pula
   o OCR, que precisa do Tesseract instalado.
5. **Escreve o relatório** (`vagas/relatorio.py`). As horas vêm do estado filtrado de cada
   vaga (cada amostra ocupada vale 10 s), e horas-avião somam as vagas: 2 aviões parados por
   1 h são 2 horas-avião. A permanência média só usa os aviões que chegaram e saíram dentro
   do trecho. Como as vagas do fundo erram mais, as horas por companhia saem também só com
   V1–V5.

**Saídas** em `experiments/relatorios/<video>/` (ou `<video>_<inicio>-<fim>/` para um
trecho; `--saida` escolhe outra pasta):

| Arquivo | Conteúdo |
|---|---|
| `relatorio.md` | o relatório: resumo, tabelas por vaga, por companhia e por hora, e um avião por linha |
| `por_vaga.csv` | horas ocupada (total e por companhia), fração do tempo, aviões, chegadas, saídas, permanência média e maior, horas encoberta |
| `por_companhia.csv` | horas-avião paradas (todas as vagas e só V1–V5), aviões, chegadas, saídas, permanência média, média e máximo de aviões ao mesmo tempo |
| `por_hora.csv` | média de aviões parados de cada companhia em cada hora do relógio |
| `ocupacoes.csv` | um avião por linha: vaga, companhia, chegada, saída e permanência |
| `relatorio.png` | horas por vaga, horas-avião por companhia e aviões parados ao longo do tempo |
| `linha_do_tempo.png` | a ocupação de cada vaga (a mesma figura do `vagas/eventos.py`) |
| `conferencia.jpg` | um quadro com as vagas alinhadas e as caudas detectadas, para conferir o alinhamento |
| `observacoes.json` | o que foi visto em cada amostra (o `--reusar` lê daqui) |

Com `--todos`, saem também `experiments/relatorios/resumo.md`, `resumo_companhias.csv` e
`resumo_vagas.csv`, juntando os vídeos.

Antes de usar os números de um vídeo novo, confira o `conferencia.jpg` e a linha do tempo.
Os overlays da live mudam com o tempo, e só o banner conhecido (seção 9.4) é reconhecido: um
overlay novo sobre uma vaga pode virar ocupação falsa.

---

## 14. Resultados

### Detecção de caudas e ocupação por quadro (`vagas/ocupacao.py avaliar`)

| Conjunto | Caudas: F1 (precisão / revocação) | Dia / noite (F1) | Vagas: acurácia (F1) |
|---|---|---|---|
| treino | 0,838 (0,834 / 0,843) | 0,855 / 0,795 | 0,891 (0,928) |
| validação (14/08) | 0,819 (0,811 / 0,827) | 0,807 / 0,836 | 0,875 (0,914) |
| teste (video1BQ) | 0,886 (0,884 / 0,889) | 0,896 / 0,839 | 0,948 (0,966) |

### Companhia (mesmo teste da CNN e do YOLO)

| Método | Validação | Teste |
|---|---|---|
| HSV + k-NN nos recortes anotados | 90,6% | 93,9% (GOL 95,3%, LATAM 100%, AZUL 78,6%, outra 56,2%) |
| HSV + k-NN na mancha detectada | 79,9% | 89,9% |
| CNN (cnn_003) nos recortes anotados | | 97,3% |

Com o voto ao longo de cada ocupação, a companhia ficou certa em todos os eventos casados
com o gabarito.

### Eventos contra o gabarito

| | 30/07, 13:00–15:00 (treino) | video1BQ, 10:00–12:00 (teste) |
|---|---|---|
| Ocupada ou vazia, amostra a amostra | 0,968 → 0,975 com os filtros | 0,863 → 0,874 com os filtros |
| Chegadas: certas / gabarito / sistema | 12 / 13 / 13 (F1 0,92) | 8 / 12 / 13 (F1 0,64) |
| Saídas: certas / gabarito / sistema | 12 / 13 / 13 (F1 0,92) | 9 / 12 / 13 (F1 0,72) |
| Erro médio de horário (chegada / saída) | 12 s / 18 s | 26 s / 10 s |
| F1 aceitando a vaga vizinha (chegada / saída) | 0,92 / 0,92 | 0,72 / 0,80 |
| F1 só pela companhia, qualquer vaga | 0,92 / 0,92 | 0,72 / 0,80 |
| Chegadas por companhia (gabarito / sistema) | GOL 5/5, LATAM 6/6, AZUL 2/2 | GOL 5/6, LATAM 6/7, AZUL 1/0 |

No teste, por vaga (acurácia amostra a amostra):

| V1 | V2 | V3 | V4 | V5 | V6 | V7 | V8 |
|---|---|---|---|---|---|---|---|
| 0,990 | 0,990 | 0,994 | 0,988 | 0,976 | 0,850 | 0,707 | 0,498 |

Nas vagas **V1 a V5**, o teste acerta 8 de 9 chegadas e 8 de 9 saídas, sem nenhum evento a
mais. Os erros ficam nas vagas do fundo (seção 15).

### Chegadas por companhia nos vídeos inteiros

| Vídeo | Relógio | GOL | LATAM | AZUL | Outra | Total | Só V1–V5 |
|---|---|---|---|---|---|---|---|
| 30/07 | 12:24 → 00:01 | 20 | 29 | 12 | 0 | 61 | 39 |
| 14/08 | 12:28 → 00:01 | 17 | 31 | 9 | 3 | 60 | 40 |
| 15/08 | 12:24 → 00:01 | 21 | 23 | 6 | 3 | 53 | 30 |
| video1BQ | 08:26 → 20:16 | 37 | 31 | 7 | 0 | 75 | 41 |

Esses totais incluem a noite e as vagas V6–V8, que nenhum gabarito cobre bem; a coluna
"Só V1–V5" é a mais confiável.

### Horas paradas nos vídeos inteiros (`descrever_video.py --todos`)

Horas-avião paradas por companhia; entre parênteses, só V1–V5.

| Vídeo | GOL | LATAM | AZUL | Outra | Total |
|---|---|---|---|---|---|
| 30/07 | 34,5 (24,6) | 31,0 (15,5) | 5,6 (4,4) | 0,0 (0,0) | 71,1 (44,5) |
| 14/08 | 27,6 (15,7) | 29,1 (18,3) | 5,6 (4,5) | 1,4 (1,4) | 63,7 (39,9) |
| 15/08 | 29,0 (20,2) | 28,4 (16,7) | 3,5 (1,4) | 2,3 (0,2) | 63,2 (38,5) |
| video1BQ | 35,1 (21,2) | 34,1 (18,5) | 3,5 (2,8) | 0,0 (0,0) | 72,7 (42,6) |

Em média, ficam de 5,4 a 6,1 aviões parados ao mesmo tempo. A V8 aparece ocupada de 87% a
89% do tempo nos 4 vídeos, outro sinal do erro nas vagas do fundo.

### Figuras

- `experiments/eventos/comparacao_video1BQ.png` e `comparacao_30-07-26.png`: sistema × gabarito.
- `experiments/eventos/linha_do_tempo_<video>.png`: ocupação ao longo de cada vídeo.
- `experiments/eventos/resumo_por_video.png`: chegadas por companhia.
- `experiments/relatorios/<video>/relatorio.png`: horas por vaga e por companhia.
- `experiments/vagas/bases_das_caudas.png`: por que os polígonos se sobrepõem.
- `experiments/ocupacao/modelo_cor_HxS.png`: a tabela de cor da cauda.

---

## 15. Limitações

- **Vagas do fundo (V6–V8).** As caudas ficam pequenas e se sobrepõem, e a posição da
  cauda não basta para saber a vaga quando o avião não parou bem encaixado. No teste, até
  a anotação manual da V7 e da V8 foi difícil, e o sistema trocou as duas. A cauda da V8
  também fica escondida atrás da cauda do avião da V7.
- **Noite.** A detecção piora, e não há gabarito de eventos à noite. Exemplo: no video1BQ,
  às 19:38, o sistema viu por 6 min uma "cauda AZUL" na V1 que era só o asfalto escuro.
- **Gabarito pequeno.** São 2 trechos de 2 h, ambos de dia: 25 chegadas e 25 saídas.
- **Uma câmera, muito inclinada.** A homografia só vale para o chão; a vista de cima não
  mostra a posição real das caudas, só pinta as vagas.
- **Vídeo novo.** Precisa ser da mesma câmera, em 1280×720, e só o banner conhecido é
  reconhecido como overlay (seção 9.4).
- **Tempo de processamento.** Cerca de 0,2 s por amostra em CPU (~13 min por vídeo de 12 h).

---

## 16. Testes

```powershell
python -m tests.test_filtros       # filtros e morfologia contra o OpenCV
python -m tests.test_componentes   # componentes conexos contra o OpenCV
python -m tests.test_registro      # correlação de fase: sintético e vídeos reais
python -m tests.test_homografia    # DLT e warp contra o OpenCV
python -m tests.test_eventos       # mediana, histerese, eventos e casamento (sintético)
python -m tests.test_overlays      # NCC do banner e amostras encobertas (sintético)
python -m tests.test_relatorio     # horas do relatório e hora do relógio por OCR (sintético)
```

`test_registro` usa os vídeos de `data/`; os outros rodam sem dados.

## 17. Rodar tudo do zero

Com os dados do Drive no lugar e o ambiente ativado:

```powershell
# 1. vagas (já estão em config/regioes.json; só se quiser redesenhar)
python -m vagas.definir_regioes --video 30-07 --tempo 01:00:00

# 2. âncoras, detector e classificador
python -m vagas.ancoras
python -m vagas.ocupacao treinar
python -m vagas.ocupacao ajustar
python -m vagas.ocupacao avaliar
python -m classificacao.hsv_knn
python -m vagas.eventos --ajustar-recorte

# 3. overlay que aparece e some (já está em config/)
python -m vagas.overlays --video video1BQ --tempo 01:38:40 --nome banner_maquete_azul --retangulo 0 258 360 462

# 4. eventos nos vídeos inteiros (~13 min cada) e comparação com o gabarito
python -m vagas.eventos --video 30-07
python -m vagas.eventos --video 14-08
python -m vagas.eventos --video 15-08
python -m vagas.eventos --video video1BQ
python -m vagas.eventos --resumo

# 5. vista de cima e vídeo
python -m geometria.marcar_vista --satelite "caminho\do\print.png"
python app.py --video video1BQ --inicio 01:34:00 --fim 03:34:00

# 6. relatório de horas por vaga e por companhia (usa as observações do passo 4)
python descrever_video.py --todos
```

## 18. Equipe e uso de IA

Equipe: Eduardo e Matheus Felipe.

| Parte | Responsável |
|---|---|
| Dataset, anotações das caudas, OCR do relógio, CNN e YOLO (seção 5) | Eduardo |
| Vagas, ocupação, gabarito, eventos e relatório de vídeo novo (seções 7, 9, 10 e 13) | Matheus Felipe |
| Classificação por cor, homografia, vista de cima e vídeo (seções 8, 11 e 12) | a definir |

**Uso de IA.** O código das pastas `cv/`, `geometria/`, `vagas/`, `classificacao/` e
`tests/`, o `app.py`, o `descrever_video.py` e este README foram escritos com a ajuda do assistente Claude
(Anthropic), a partir das decisões, das anotações e das verificações da equipe.
