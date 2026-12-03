"""
Regiões desenhadas sobre o quadro da câmera, guardadas em JSON.

Três tipos de polígono:
- vagas:     onde fica a cauda de um avião estacionado em cada vaga (V1, V2, ...)
- overlays:  partes cobertas pelos anúncios e painéis da live (ignoradas)
- estatico:  áreas sem objetos em movimento (prédios, cidade), usadas para
             alinhar vídeos com enquadramentos diferentes (geometria/registro.py)

Os pontos ficam nas coordenadas do quadro de referência. Para outro vídeo,
basta somar o deslocamento estimado pelo registro (deslocar_configuracao).
"""

import copy
import json
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_PADRAO = RAIZ / "config" / "regioes.json"

TIPOS = ("vagas", "overlays", "estatico")


def nova_configuracao(video, segundos, largura, altura, imagem_referencia):
    return {
        "referencia": {
            "video": Path(video).name,
            "segundos": float(segundos),
            "largura": int(largura),
            "altura": int(altura),
            "imagem": str(imagem_referencia),
        },
        "vagas": [],      # [{"id": "V1", "pontos": [[x, y], ...]}, ...]
        "overlays": [],   # [[[x, y], ...], ...]
        "estatico": [],   # [[[x, y], ...], ...]
    }


def salvar(cfg, caminho=CAMINHO_PADRAO):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def carregar(caminho=CAMINHO_PADRAO):
    with open(caminho, "r", encoding="utf-8") as f:
        return json.load(f)


def poligonos(cfg, tipo):
    """Lista de polígonos (arrays N x 2) de um tipo."""
    if tipo == "vagas":
        return [np.asarray(v["pontos"], dtype=np.float32) for v in cfg["vagas"]]
    return [np.asarray(p, dtype=np.float32) for p in cfg[tipo]]


def mascara_poligonos(forma, lista_pontos):
    """Máscara booleana (altura x largura) com o interior dos polígonos."""
    altura, largura = forma[:2]
    mascara = np.zeros((altura, largura), dtype=np.uint8)
    for pontos in lista_pontos:
        pts = np.round(np.asarray(pontos)).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mascara, [pts], 1)
    return mascara.astype(bool)


def mascara_vaga(cfg, forma, id_vaga):
    for vaga in cfg["vagas"]:
        if vaga["id"] == id_vaga:
            return mascara_poligonos(forma, [vaga["pontos"]])
    raise KeyError(f"Vaga {id_vaga} não existe na configuração.")


def mascara_valida(cfg, forma):
    """True onde a imagem é utilizável (fora dos overlays)."""
    return ~mascara_poligonos(forma, cfg["overlays"])


def recortar(quadro, pontos, margem=0):
    """Recorte retangular em volta do polígono e a máscara do polígono nesse recorte."""
    pontos = np.asarray(pontos, dtype=np.float32)
    altura, largura = quadro.shape[:2]
    x0 = max(int(np.floor(pontos[:, 0].min())) - margem, 0)
    y0 = max(int(np.floor(pontos[:, 1].min())) - margem, 0)
    x1 = min(int(np.ceil(pontos[:, 0].max())) + margem + 1, largura)
    y1 = min(int(np.ceil(pontos[:, 1].max())) + margem + 1, altura)
    recorte = quadro[y0:y1, x0:x1]
    mascara = mascara_poligonos(recorte.shape, [pontos - np.array([x0, y0])])
    return recorte, mascara, (x0, y0, x1, y1)


def deslocar_configuracao(cfg, dx, dy):
    """
    Cópia da configuração com as vagas e as áreas estáticas deslocadas de (dx, dy).

    Os overlays NÃO mudam: os painéis são desenhados pela live por cima do
    vídeo, então ficam no mesmo lugar da tela mesmo quando a câmera se mexe.
    (Em outro vídeo os painéis podem ser outros; confira com a ferramenta.)
    """
    novo = copy.deepcopy(cfg)
    for vaga in novo["vagas"]:
        vaga["pontos"] = [[x + dx, y + dy] for x, y in vaga["pontos"]]
    novo["estatico"] = [[[x + dx, y + dy] for x, y in p] for p in novo["estatico"]]
    novo["deslocamento_aplicado"] = [float(dx), float(dy)]
    return novo


def numero_vaga(id_vaga):
    """'V12' -> 12 (para ordenar e achar o próximo número livre)."""
    return int(str(id_vaga).lstrip("Vv") or 0)


def poligono_sob_ponto(cfg, tipo, x, y):
    """Índice do polígono do tipo que contém o ponto (x, y), ou None."""
    for i, pontos in enumerate(poligonos(cfg, tipo)):
        contorno = pontos.reshape(-1, 1, 2)
        if cv2.pointPolygonTest(contorno, (float(x), float(y)), False) >= 0:
            return i
    return None


# ============================================================
# DESENHO (usado pela ferramenta e pela aplicação)
# ============================================================

CORES = {
    "vagas": (60, 200, 60),
    "overlays": (40, 40, 220),
    "estatico": (220, 140, 40),
}


def desenhar(quadro, cfg, alpha=0.25, rotulos=True):
    """Desenha todos os polígonos semitransparentes sobre uma cópia do quadro."""
    saida = quadro.copy()
    camada = quadro.copy()
    for tipo in TIPOS:
        for pontos in poligonos(cfg, tipo):
            pts = np.round(pontos).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(camada, [pts], CORES[tipo])
            cv2.polylines(saida, [pts], True, CORES[tipo], 2, cv2.LINE_AA)
    saida = cv2.addWeighted(camada, alpha, saida, 1 - alpha, 0)

    if rotulos:
        for vaga in cfg["vagas"]:
            pts = np.asarray(vaga["pontos"])
            x, y = int(pts[:, 0].mean()), int(pts[:, 1].min()) - 6
            cv2.putText(saida, vaga["id"], (x - 12, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(saida, vaga["id"], (x - 12, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return saida
