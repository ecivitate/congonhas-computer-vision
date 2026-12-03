"""
Classificador clássico da companhia: histograma de cor (HSV) + k vizinhos mais próximos.

Característica de cada cauda: histograma 3D de matiz (18 faixas) x saturação (3)
x brilho (3), só com os pixels coloridos (S >= 40 e V >= 30). Assim o céu, o
asfalto e a fuselagem branca, que aparecem em todos os recortes, não pesam.
O histograma é normalizado para somar 1.

Distância: Hellinger, d(a, b) = || sqrt(a) - sqrt(b) ||, apropriada para
comparar distribuições. Classe: voto entre os k = 5 mais próximos.

Treino e teste usam os MESMOS recortes e a MESMA divisão por vídeo da CNN
(data/dataset_v1/congonhas2COCO/crops_pad-5), então os números são comparáveis.

    python -m classificacao.hsv_knn
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv import filtros
from cv.video import ler_imagem

RAIZ = Path(__file__).resolve().parents[1]
PASTA_RECORTES = RAIZ / "data" / "dataset_v1" / "congonhas2COCO" / "crops_pad-5"
CSV_IMAGENS = RAIZ / "data" / "metadata" / "images_v1.csv"
CAMINHO_MODELO = RAIZ / "config" / "hsv_knn.npz"
PASTA_RESULTADOS = RAIZ / "experiments" / "hsv_knn"

CLASSES = ["tail_azul", "tail_gol", "tail_latam", "tail_other"]
NOMES = {"tail_azul": "azul", "tail_gol": "gol", "tail_latam": "latam", "tail_other": "outra"}

BINS_H, BINS_S, BINS_V = 18, 3, 3
S_MIN, V_MIN = 40, 30
K = 5


def caracteristica(img_bgr, mascara=None):
    """Histograma H x S x V dos pixels coloridos (vetor de 162 posições, soma 1)."""
    hsv = filtros.bgr_para_hsv(img_bgr)
    colorido = (hsv[..., 1] >= S_MIN) & (hsv[..., 2] >= V_MIN)
    if mascara is not None:
        colorido &= mascara
    h = hsv[..., 0][colorido]
    s = hsv[..., 1][colorido]
    v = hsv[..., 2][colorido]
    ih = np.clip((h / 180.0 * BINS_H).astype(np.int64), 0, BINS_H - 1)
    is_ = np.clip(((s - S_MIN) / (256.0 - S_MIN) * BINS_S).astype(np.int64), 0, BINS_S - 1)
    iv = np.clip(((v - V_MIN) / (256.0 - V_MIN) * BINS_V).astype(np.int64), 0, BINS_V - 1)
    indice = (ih * BINS_S + is_) * BINS_V + iv
    hist = np.bincount(indice, minlength=BINS_H * BINS_S * BINS_V).astype(np.float32)
    total = hist.sum()
    return hist / total if total > 0 else hist


def _raiz(x):
    return np.sqrt(np.maximum(x, 0))


def classificar(modelo_x, modelo_y, x, k=K):
    """Rótulos previstos (índices de CLASSES) para as linhas de x, por k-NN com Hellinger."""
    a = _raiz(np.atleast_2d(x))
    b = _raiz(modelo_x)
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    vizinhos = np.argsort(d2, axis=1)[:, :k]
    previstos = []
    for linha, viz in zip(d2, vizinhos):
        votos = np.bincount(modelo_y[viz], minlength=len(CLASSES))
        empatados = np.flatnonzero(votos == votos.max())
        if len(empatados) == 1:
            previstos.append(int(empatados[0]))
        else:  # empate: fica a classe do vizinho mais próximo entre as empatadas
            previstos.append(int(next(modelo_y[v] for v in viz if modelo_y[v] in empatados)))
    return np.array(previstos)


def carregar_conjunto(split):
    xs, ys, nomes = [], [], []
    for i, classe in enumerate(CLASSES):
        for arquivo in sorted((PASTA_RECORTES / split / classe).glob("*.jpg")):
            xs.append(caracteristica(ler_imagem(arquivo)))
            ys.append(i)
            nomes.append(arquivo.name)
    return np.array(xs), np.array(ys), nomes


def periodo_dos_recortes(nomes):
    """O nome do recorte começa com o id da imagem (0123_...). Busca o período dela."""
    import json
    coco = RAIZ / "data" / "dataset_v1" / "congonhas2COCO" / "annotations" / "instances_Train.json"
    id_para_arquivo = {im["id"]: im["file_name"].split("/")[-1]
                       for im in json.loads(coco.read_text(encoding="utf-8"))["images"]}
    with open(CSV_IMAGENS, encoding="utf-8") as f:
        periodo = {l["filename"]: l["period"] for l in csv.DictReader(f)}
    return [periodo.get(id_para_arquivo.get(int(n.split("_")[0]), ""), "") for n in nomes]


def matriz_confusao(y, p):
    m = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def relatorio(nome, y, p, periodos=None):
    acc = (y == p).mean()
    print(f"\n{nome}: {len(y)} caudas, acurácia {acc:.1%}")
    m = matriz_confusao(y, p)
    print("  real \\ previsto " + " ".join(f"{NOMES[c]:>6s}" for c in CLASSES) + "   acerto")
    for i, c in enumerate(CLASSES):
        total = m[i].sum()
        print(f"  {NOMES[c]:>15s} " + " ".join(f"{v:6d}" for v in m[i])
              + (f"   {m[i, i] / total:6.1%}" if total else ""))
    if periodos is not None:
        for per in sorted(set(periodos)):
            sel = np.array([q == per for q in periodos])
            if sel.any():
                print(f"  {per or '?':6s}: {sel.sum():4d} caudas, acurácia {(y[sel] == p[sel]).mean():.1%}")
    return acc, m


def main():
    inicio = time.perf_counter()
    x_tr, y_tr, _ = carregar_conjunto("train")
    x_va, y_va, n_va = carregar_conjunto("val")
    x_te, y_te, n_te = carregar_conjunto("test")
    print(f"Características extraídas em {time.perf_counter() - inicio:.1f} s "
          f"(treino {len(y_tr)}, validação {len(y_va)}, teste {len(y_te)})")

    # escolhe k na validação
    melhores = []
    for k in (1, 3, 5, 7, 9, 15):
        acc = (classificar(x_tr, y_tr, x_va, k) == y_va).mean()
        melhores.append((acc, -k))
        print(f"  k = {k:2d}: acurácia na validação {acc:.1%}")
    k = -max(melhores)[1]
    print(f"k escolhido: {k}")

    relatorio("Validação (14/08)", y_va, classificar(x_tr, y_tr, x_va, k), periodo_dos_recortes(n_va))
    p_te = classificar(x_tr, y_tr, x_te, k)
    acc, m = relatorio("Teste (video1BQ)", y_te, p_te, periodo_dos_recortes(n_te))

    CAMINHO_MODELO.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CAMINHO_MODELO, x=x_tr, y=y_tr, k=k)
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    with open(PASTA_RESULTADOS / "previsoes_teste.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["recorte", "real", "previsto", "acertou"])
        for nome, a, b in zip(n_te, y_te, p_te):
            w.writerow([nome, CLASSES[a], CLASSES[b], a == b])
    print(f"\nModelo salvo em {CAMINHO_MODELO.relative_to(RAIZ)}; previsões em "
          f"{(PASTA_RESULTADOS / 'previsoes_teste.csv').relative_to(RAIZ)}")


def carregar_modelo():
    dados = np.load(CAMINHO_MODELO)
    return dados["x"], dados["y"], int(dados["k"])


if __name__ == "__main__":
    main()
