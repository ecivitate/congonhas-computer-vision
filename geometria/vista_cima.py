"""
Vista de cima sintética das vagas.

Com config/vista_cima.json (feito com geometria/marcar_vista.py):
    o print de satélite com cada vaga pintada pela cor da companhia que a ocupa
    e, por baixo, o chão visto pela câmera levado para a vista de cima pela
    homografia (perspectiva inversa, geometria/homografia.py).
Sem ele:
    uma vista esquemática, com as vagas lado a lado.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from cv.video import ler_imagem
from geometria.homografia import transformar_imagem, transladar
from vagas import regioes

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_VISTA = RAIZ / "config" / "vista_cima.json"

# mesmas cores das figuras (vagas/eventos.py), em BGR
CORES_BGR = {"gol": (48, 114, 244), "latam": (148, 184, 0), "azul": (224, 125, 37),
             "outra": (107, 107, 107), "?": (176, 176, 176)}
TEXTO_BGR = {"gol": (25, 25, 25), "latam": (25, 25, 25), "azul": (255, 255, 255),
             "outra": (255, 255, 255), "?": (25, 25, 25)}


def _texto(img, texto, centro, escala=0.5, cor=(255, 255, 255), contorno=(0, 0, 0)):
    (w, h), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 1)
    org = (int(centro[0] - w / 2), int(centro[1] + h / 2))
    cv2.putText(img, texto, org, cv2.FONT_HERSHEY_SIMPLEX, escala, contorno, 3, cv2.LINE_AA)
    cv2.putText(img, texto, org, cv2.FONT_HERSHEY_SIMPLEX, escala, cor, 1, cv2.LINE_AA)


class VistaCima:
    """Vista de cima a partir do print de satélite e da homografia câmera -> print."""

    def __init__(self, caminho=CAMINHO_VISTA, altura=None):
        cfg = json.loads(Path(caminho).read_text(encoding="utf-8"))
        self.satelite = ler_imagem(RAIZ / cfg["satelite"])
        self.H = np.array(cfg["H"], dtype=np.float64) if cfg.get("H") else None
        self.vagas = {v["id"]: np.array(v["pontos"], dtype=np.float64) for v in cfg["vagas"]}
        h = self.satelite.shape[0]
        self.escala = (altura / h) if altura else 1.0

    @staticmethod
    def disponivel():
        return CAMINHO_VISTA.exists()

    def projetar_camera(self, quadro, cfg_video=None, dx=0.0, dy=0.0):
        """Chão da câmera na vista de cima. Os overlays da live ficam de fora."""
        valido = np.full(quadro.shape[:2], 255, np.uint8)
        if cfg_video is not None:
            valido[~regioes.mascara_valida(cfg_video, quadro.shape)] = 0
        bgra = np.dstack([quadro, valido])
        h, w = self.satelite.shape[:2]
        proj, dentro = transformar_imagem(bgra, transladar(self.H, dx, dy), w, h)
        return proj[..., :3], dentro & (proj[..., 3] > 127)

    def desenhar(self, estados, quadro=None, cfg_video=None, dx=0.0, dy=0.0, alpha_camera=0.5):
        """estados: {vaga: companhia ('' se vazia)}."""
        img = self.satelite.copy()
        if quadro is not None and self.H is not None:
            proj, mascara = self.projetar_camera(quadro, cfg_video, dx, dy)
            img[mascara] = (alpha_camera * proj[mascara] + (1 - alpha_camera) * img[mascara]).astype(np.uint8)
        if self.escala != 1.0:
            img = cv2.resize(img, None, fx=self.escala, fy=self.escala, interpolation=cv2.INTER_LINEAR)

        camada = img.copy()
        polis = {v: np.round(p * self.escala).astype(np.int32) for v, p in self.vagas.items()}
        for v, p in polis.items():
            if estados.get(v):
                cv2.fillPoly(camada, [p], CORES_BGR.get(estados[v], CORES_BGR["?"]), cv2.LINE_AA)
        img = cv2.addWeighted(camada, 0.65, img, 0.35, 0)
        for v, p in polis.items():
            cia = estados.get(v, "")
            cv2.polylines(img, [p], True, CORES_BGR.get(cia, CORES_BGR["?"]) if cia else (255, 255, 255),
                          2, cv2.LINE_AA)
            _texto(img, f"{v} {cia.upper()}" if cia else v, p.mean(axis=0), 0.45)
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
