"""
As caudas anotadas pelo Eduardo (data/metadata/crops_v1.csv), já trazidas
para as coordenadas do quadro de referência.

Os 8 vídeos anotados têm dois enquadramentos (a câmera foi reposicionada),
então cada vídeo é alinhado à referência por correlação de fase, usando uma
imagem anotada de dia desse vídeo.
"""

import csv
import json
from pathlib import Path

import numpy as np

from cv.video import ler_imagem
from geometria.registro import deslocamento_entre_videos

RAIZ = Path(__file__).resolve().parents[1]
PASTA_IMAGENS = RAIZ / "data" / "dataset_v1" / "congonhas2COCO" / "images" / "Train"
CSV_CAUDAS = RAIZ / "data" / "metadata" / "crops_v1.csv"
CSV_IMAGENS = RAIZ / "data" / "metadata" / "images_v1.csv"
CACHE = RAIZ / "config" / "deslocamentos_anotados.json"


def carregar_imagens():
    with open(CSV_IMAGENS, encoding="utf-8") as f:
        return {linha["filename"]: linha for linha in csv.DictReader(f)}


def carregar_caudas():
    with open(CSV_CAUDAS, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def deslocamentos_por_video(cfg, quadro_ref, recalcular=False):
    """{video: (dx, dy, pico)} de cada vídeo anotado em relação à referência."""
    chave_ref = f'{cfg["referencia"]["video"]}@{cfg["referencia"]["segundos"]:.0f}'
    if CACHE.exists() and not recalcular:
        cache = json.loads(CACHE.read_text(encoding="utf-8"))
        if cache.get("referencia") == chave_ref:
            return {v: tuple(d) for v, d in cache["videos"].items()}

    imagens = carregar_imagens()
    por_video = {}
    for nome, linha in imagens.items():
        por_video.setdefault(linha["source_video"], []).append(linha)

    deslocamentos = {}
    for video, linhas in sorted(por_video.items()):
        de_dia = [l for l in linhas if l["period"] == "day"] or linhas
        de_dia.sort(key=lambda l: l["timestamp_video"])
        melhor = None
        # tenta algumas imagens de dia e fica com a de maior confiança
        for linha in de_dia[len(de_dia) // 3::max(len(de_dia) // 4, 1)][:4]:
            img = ler_imagem(PASTA_IMAGENS / linha["filename"])
            d = deslocamento_entre_videos(quadro_ref, img, cfg)
            if melhor is None or d[2] > melhor[2]:
                melhor = d
        deslocamentos[video] = tuple(float(v) for v in melhor)

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"referencia": chave_ref, "videos": deslocamentos},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    return deslocamentos


def caudas_alinhadas(cfg, quadro_ref, splits=None):
    """
    Lista de caudas com a caixa já em coordenadas da referência.
    Cada item: filename, video, split, periodo, classe, caixa (x0, y0, x1, y1)
    e base (x do centro, y de baixo), que é onde a cauda encontra a fuselagem.
    """
    imagens = carregar_imagens()
    deslocamentos = deslocamentos_por_video(cfg, quadro_ref)
    saida = []
    for linha in carregar_caudas():
        if splits is not None and linha["split"] not in splits:
            continue
        dx, dy, _ = deslocamentos[linha["source_video"]]
        x0 = float(linha["bbox_x"]) - dx
        y0 = float(linha["bbox_y"]) - dy
        x1 = x0 + float(linha["bbox_width"])
        y1 = y0 + float(linha["bbox_height"])
        saida.append({
            "filename": linha["filename"],
            "video": linha["source_video"],
            "split": linha["split"],
            "periodo": imagens.get(linha["filename"], {}).get("period", ""),
            "classe": linha["class_name"],
            "caixa": (x0, y0, x1, y1),
            "base": ((x0 + x1) / 2.0, y1),
        })
    return saida


def bases(caudas):
    return np.array([c["base"] for c in caudas], dtype=np.float64).reshape(-1, 2)


def centros(caudas):
    return np.array([((c["caixa"][0] + c["caixa"][2]) / 2.0, (c["caixa"][1] + c["caixa"][3]) / 2.0)
                     for c in caudas], dtype=np.float64).reshape(-1, 2)
