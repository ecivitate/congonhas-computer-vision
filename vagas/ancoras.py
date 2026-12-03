"""
Âncora de cada vaga: o ponto onde a base da cauda costuma ficar (mediana das
caudas anotadas nos vídeos de TREINO). Serve para dizer em qual vaga está uma
cauda detectada quando os polígonos se sobrepõem.

O que os dados mostraram (python -m vagas.ancoras gera a figura):
numa mesma vaga, a base da cauda aparece em posições diferentes conforme o
tipo de avião e onde ele parou. A variação é de 30 a 60 px, na diagonal da
fila de vagas, quase a distância entre duas vagas vizinhas (~80 px). É por
isso que a V3 precisou invadir a V4. Então:
- o polígono diz em quais vagas a cauda PODE estar (pelo centro da cauda);
- entre essas, fica a vaga cuja âncora está mais perto da base da cauda.

    python -m vagas.ancoras
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv.video import ler_imagem, salvar_imagem
from vagas import regioes
from vagas.dados_anotados import caudas_alinhadas, bases, centros

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_ANCORAS = RAIZ / "config" / "ancoras.json"
PASTA_FIGURAS = RAIZ / "experiments" / "vagas"

CORES = [(0, 140, 255), (200, 0, 200), (255, 200, 0), (60, 200, 60),
         (0, 0, 230), (230, 230, 0), (160, 80, 255), (255, 255, 255)]


def candidatos(cfg, pontos, margem=10.0):
    """Matriz N x K: o ponto i está dentro (ou a até `margem` px) do polígono da vaga k?"""
    contornos = [p.reshape(-1, 1, 2) for p in regioes.poligonos(cfg, "vagas")]
    pontos = np.atleast_2d(np.asarray(pontos, dtype=np.float64))
    return np.array([[cv2.pointPolygonTest(c, (float(x), float(y)), True) >= -margem
                      for c in contornos] for x, y in pontos]).reshape(len(pontos), len(contornos))


def aprender_ancoras(cfg, bases_pts, centros_pts):
    """Mediana das bases das caudas cujo centro cai num único polígono."""
    ids = [v["id"] for v in cfg["vagas"]]
    cand = candidatos(cfg, centros_pts, margem=0.0)
    unico = cand.sum(axis=1) == 1
    ancoras = {}
    for k, v in enumerate(ids):
        sel = unico & cand[:, k]
        if sel.sum() < 3:
            continue
        pts = bases_pts[sel]
        centro = np.median(pts, axis=0)
        dist = np.linalg.norm(pts - centro, axis=1)
        ancoras[v] = {"x": float(centro[0]), "y": float(centro[1]),
                      "dispersao": float(np.percentile(dist, 90)), "n": int(sel.sum())}
    return ancoras


def atribuir(ancoras, ids, cand, bases_pts):
    """
    Vaga de cada cauda de UM quadro, no máximo uma cauda por vaga.

    Associação gulosa (como no rastreamento): ordena todos os pares
    (cauda, vaga candidata) pela distância entre a base e a âncora e vai
    aceitando do mais perto para o mais longe, pulando cauda ou vaga já usada.
    Quando duas vagas vizinhas estão ocupadas, isso preserva a ordem na fila.
    """
    bases_pts = np.atleast_2d(np.asarray(bases_pts, dtype=np.float64))
    pares = []
    for i, (linha, (x, y)) in enumerate(zip(cand, bases_pts)):
        for k, v in enumerate(ids):
            if linha[k] and v in ancoras:
                pares.append((np.hypot(x - ancoras[v]["x"], y - ancoras[v]["y"]), i, v))
    pares.sort()
    saida = [None] * len(bases_pts)
    usadas = set()
    for _, i, v in pares:
        if saida[i] is None and v not in usadas:
            saida[i] = v
            usadas.add(v)
    return saida


def atribuir_por_quadro(ancoras, cfg, caudas):
    """Aplica `atribuir` separadamente em cada quadro anotado."""
    ids = [v["id"] for v in cfg["vagas"]]
    saida = [None] * len(caudas)
    por_quadro = {}
    for i, cauda in enumerate(caudas):
        por_quadro.setdefault(cauda["filename"], []).append(i)
    for indices in por_quadro.values():
        grupo = [caudas[i] for i in indices]
        vagas = atribuir(ancoras, ids, candidatos(cfg, centros(grupo)), bases(grupo))
        for i, v in zip(indices, vagas):
            saida[i] = v
    return saida


def deslocar_ancoras(ancoras, dx, dy):
    return {v: {**a, "x": a["x"] + dx, "y": a["y"] + dy} for v, a in ancoras.items()}


def salvar_ancoras(ancoras, caminho=CAMINHO_ANCORAS):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(ancoras, ensure_ascii=False, indent=1), encoding="utf-8")


def carregar_ancoras(caminho=CAMINHO_ANCORAS):
    return json.loads(Path(caminho).read_text(encoding="utf-8"))


def figura(quadro_ref, cfg, ancoras, bases_pts, vagas_pts):
    img = regioes.desenhar(quadro_ref, cfg, alpha=0.05, rotulos=True)
    ids = [v["id"] for v in cfg["vagas"]]
    cor = {v: CORES[i % len(CORES)] for i, v in enumerate(ids)}
    for (x, y), v in zip(bases_pts, vagas_pts):
        cv2.circle(img, (int(round(x)), int(round(y))), 3, cor[v] if v else (70, 70, 70), -1, cv2.LINE_AA)
    for v, a in ancoras.items():
        centro = (int(round(a["x"])), int(round(a["y"])))
        cv2.circle(img, centro, int(round(a["dispersao"])), cor[v], 1, cv2.LINE_AA)
        cv2.drawMarker(img, centro, (0, 0, 0), cv2.MARKER_CROSS, 14, 4)
        cv2.drawMarker(img, centro, cor[v], cv2.MARKER_CROSS, 14, 2)
    return img


def main():
    cfg = regioes.carregar()
    quadro_ref = ler_imagem(RAIZ / cfg["referencia"]["imagem"])
    ids = [v["id"] for v in cfg["vagas"]]

    treino = caudas_alinhadas(cfg, quadro_ref, splits=("train",))
    b, c = bases(treino), centros(treino)
    ancoras = aprender_ancoras(cfg, b, c)
    salvar_ancoras(ancoras)

    print(f"Âncoras aprendidas com as caudas dos vídeos de treino ({len(treino)} caudas):\n")
    print(f"{'vaga':5s} {'caudas':>7s} {'base x':>7s} {'base y':>7s} {'variação (90%)':>15s}")
    for v, a in ancoras.items():
        print(f"{v:5s} {a['n']:7d} {a['x']:7.0f} {a['y']:7.0f} {a['dispersao']:12.0f} px")
    vizinhas = [np.hypot(ancoras[a]["x"] - ancoras[b_]["x"], ancoras[a]["y"] - ancoras[b_]["y"])
                for a, b_ in zip(ids, ids[1:]) if a in ancoras and b_ in ancoras]
    print(f"\nDistância entre âncoras de vagas vizinhas: {np.min(vizinhas):.0f} a {np.max(vizinhas):.0f} px")

    print("\nCaudas que caem em alguma vaga, por conjunto (o resto é avião taxiando ou além da V8):")
    for split in ("train", "val", "test"):
        caudas = caudas_alinhadas(cfg, quadro_ref, splits=(split,))
        vagas = atribuir_por_quadro(ancoras, cfg, caudas)
        ocupadas = {}
        for cauda, v in zip(caudas, vagas):
            if v:
                ocupadas.setdefault(cauda["filename"], set()).add(v)
        media = np.mean([len(o) for o in ocupadas.values()]) if ocupadas else 0
        print(f"  {split:5s}: {sum(v is not None for v in vagas):4d} de {len(caudas):4d} caudas; "
              f"em média {media:.1f} das {len(ids)} vagas ocupadas por quadro")

    vagas_treino = atribuir_por_quadro(ancoras, cfg, treino)
    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
    caminho = PASTA_FIGURAS / "bases_das_caudas.png"
    salvar_imagem(caminho, figura(quadro_ref, cfg, ancoras, b, vagas_treino))
    print(f"\nSalvos: {CAMINHO_ANCORAS.relative_to(RAIZ)} e {caminho.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
