"""
Vista de cima sintética das vagas.

Com config/vista_cima.json (feito com geometria/marcar_vista.py):
    o print de satélite com cada vaga pintada pela cor da companhia que a ocupa
    e uma silhueta de avião apontando para o píer.
Sem ele:
    uma vista esquemática, com as vagas lado a lado.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from cv.video import ler_imagem

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_VISTA = RAIZ / "config" / "vista_cima.json"

# mesmas cores das figuras (vagas/eventos.py), em BGR
CORES_BGR = {"gol": (48, 114, 244), "latam": (148, 184, 0), "azul": (224, 125, 37),
             "outra": (107, 107, 107), "?": (176, 176, 176)}
TEXTO_BGR = {"gol": (25, 25, 25), "latam": (25, 25, 25), "azul": (255, 255, 255),
             "outra": (255, 255, 255), "?": (25, 25, 25)}

# Silhueta normalizada de avião visto de cima, nariz apontando para a direita (+x, direção do píer).
_SILHUETA_AVIAO = np.array([
    (0.50, 0.00), (0.42, 0.055), (0.14, 0.06),
    (-0.08, 0.48), (-0.16, 0.48), (-0.04, 0.06),
    (-0.34, 0.045), (-0.46, 0.19), (-0.50, 0.19), (-0.44, 0.03),
    (-0.50, 0.00),
    (-0.44, -0.03), (-0.50, -0.19), (-0.46, -0.19), (-0.34, -0.045),
    (-0.04, -0.06), (-0.16, -0.48), (-0.08, -0.48),
    (0.14, -0.06), (0.42, -0.055),
], dtype=np.float64)


def _texto(img, texto, centro, escala=0.5, cor=(255, 255, 255), contorno=(0, 0, 0)):
    (w, h), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 1)
    org = (int(centro[0] - w / 2), int(centro[1] + h / 2))
    cv2.putText(img, texto, org, cv2.FONT_HERSHEY_SIMPLEX, escala, contorno, 3, cv2.LINE_AA)
    cv2.putText(img, texto, org, cv2.FONT_HERSHEY_SIMPLEX, escala, cor, 1, cv2.LINE_AA)


def _desenhar_aviao(img, poligono, cor_bgr):
    """Desenha uma silhueta de avião centralizada no polígono da vaga, apontando para o píer (+x)."""
    xmin, ymin = poligono.min(axis=0)
    xmax, ymax = poligono.max(axis=0)
    cx, cy = poligono.mean(axis=0)
    escala = min((xmax - xmin) * 0.72, (ymax - ymin) * 0.80)
    if escala < 12:
        return
    pts = np.round(_SILHUETA_AVIAO * escala + np.array([cx, cy])).astype(np.int32)
    cv2.fillPoly(img, [pts], cor_bgr, cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (25, 25, 25), 1, cv2.LINE_AA)


class VistaCima:
    """Vista de cima sintética a partir do print de satélite e dos polígonos das vagas."""

    def __init__(self, caminho=CAMINHO_VISTA, altura=None):
        cfg = json.loads(Path(caminho).read_text(encoding="utf-8"))
        self.satelite = ler_imagem(RAIZ / cfg["satelite"])
        self.vagas = {v["id"]: np.array(v["pontos"], dtype=np.float64) for v in cfg["vagas"]}
        h = self.satelite.shape[0]
        self.escala = (altura / h) if altura else 1.0
        if self.escala != 1.0:
            self.base = cv2.resize(self.satelite, None, fx=self.escala, fy=self.escala,
                                   interpolation=cv2.INTER_AREA if self.escala < 1.0 else cv2.INTER_LINEAR)
        else:
            self.base = self.satelite.copy()
        self.polis = {v: np.round(p * self.escala).astype(np.int32) for v, p in self.vagas.items()}

    @staticmethod
    def disponivel():
        return CAMINHO_VISTA.exists()

    def desenhar(self, estados):
        """estados: {vaga: companhia ('' se vazia)}."""
        img = self.base.copy()

        # Camada translúcida: escurece vagas vazias (evita confusão com aviões estáticos do satélite)
        # e tinge vagas ocupadas com a cor da companhia.
        camada = img.copy()
        for v, p in self.polis.items():
            cia = estados.get(v, "")
            cor = CORES_BGR.get(cia, CORES_BGR["?"]) if cia else (35, 35, 35)
            cv2.fillPoly(camada, [p], cor, cv2.LINE_AA)
        img = cv2.addWeighted(camada, 0.45, img, 0.55, 0)

        for v, p in self.polis.items():
            cia = estados.get(v, "")
            if cia:
                cor = CORES_BGR.get(cia, CORES_BGR["?"])
                cv2.polylines(img, [p], True, cor, 2, cv2.LINE_AA)
                _desenhar_aviao(img, p, cor)
                _texto(img, f"{v} {cia.upper()}", p.mean(axis=0), 0.44)
            else:
                cv2.polylines(img, [p], True, (210, 210, 210), 1, cv2.LINE_AA)
                _texto(img, v, p.mean(axis=0), 0.42, (220, 220, 220))
        return img


def vista_esquematica(estados, ids, largura=420, altura=540):
    """Sem o print: as vagas como retângulos lado a lado, na ordem do píer."""
    img = np.full((altura, largura, 3), 245, np.uint8)
    n = len(ids)
    margem, topo = 20, 60
    alt_vaga = (altura - topo - margem) / n
    cv2.rectangle(img, (largura - 70, topo - 10), (largura - 40, altura - margem + 10), (200, 200, 200), -1)
    _texto(img, "pier", (largura - 55, topo - 25), 0.45, (90, 90, 90), (245, 245, 245))
    for i, v in enumerate(ids):
        y0 = int(topo + i * alt_vaga + 4)
        y1 = int(topo + (i + 1) * alt_vaga - 4)
        cia = estados.get(v, "")
        x0, x1 = 30, largura - 80
        if cia:
            cv2.rectangle(img, (x0, y0), (x1, y1), CORES_BGR.get(cia, CORES_BGR["?"]), -1)
            _texto(img, f"{v}  {cia.upper()}", ((x0 + x1) / 2, (y0 + y1) / 2), 0.55,
                   TEXTO_BGR.get(cia, (25, 25, 25)), CORES_BGR.get(cia, CORES_BGR["?"]))
        else:
            cv2.rectangle(img, (x0, y0), (x1, y1), (160, 160, 160), 1)
            _texto(img, f"{v}  vazia", ((x0 + x1) / 2, (y0 + y1) / 2), 0.5, (120, 120, 120), (245, 245, 245))
    _texto(img, "Vagas (V1 = mais perto da camera)", (largura / 2, 25), 0.5, (60, 60, 60), (245, 245, 245))
    return img
