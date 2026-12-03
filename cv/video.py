"""
Leitura de vídeo e de imagens. É a única parte que usa o OpenCV para I/O.

No Windows, cv2.imread/cv2.imwrite falham com caminhos que têm acento
(a pasta do projeto tem "Ciência", "Computação", "Período"...). Por isso as
imagens são lidas e gravadas por bytes (np.fromfile + cv2.imdecode) e o
vídeo é aberto por caminho relativo à pasta atual sempre que possível.
"""

import os
from pathlib import Path

import cv2
import numpy as np


def _caminho_para_opencv(caminho):
    """Prefere o caminho relativo à pasta atual (sem acentos quando rodamos da raiz)."""
    caminho = Path(caminho).resolve()
    try:
        return os.path.relpath(caminho, Path.cwd())
    except ValueError:  # outro disco no Windows
        return str(caminho)


def ler_imagem(caminho):
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    img = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Não foi possível ler a imagem: {caminho}")
    return img


def salvar_imagem(caminho, img):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(caminho.suffix or ".png", img)
    if not ok:
        raise RuntimeError(f"Não foi possível codificar a imagem: {caminho}")
    buffer.tofile(str(caminho))


def segundos_para_hms(segundos):
    segundos = int(round(segundos))
    return f"{segundos // 3600:02d}:{segundos % 3600 // 60:02d}:{segundos % 60:02d}"


def hms_para_segundos(texto):
    """Aceita '01:30:00', '90:00' ou '5400'."""
    partes = [float(p) for p in str(texto).split(":")]
    segundos = 0.0
    for p in partes:
        segundos = segundos * 60 + p
    return segundos


class LeitorVideo:
    """Abre um vídeo e devolve quadros por tempo (em segundos)."""

    def __init__(self, caminho):
        self.caminho = Path(caminho)
        self.cap = cv2.VideoCapture(_caminho_para_opencv(self.caminho))
        if not self.cap.isOpened():
            raise RuntimeError(f"Não foi possível abrir o vídeo: {self.caminho}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_quadros = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duracao = self.total_quadros / self.fps if self.total_quadros else 0.0
        self.largura = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.altura = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def quadro_em(self, segundos):
        """Quadro mais próximo do tempo pedido (ou None se passar do fim)."""
        segundos = max(0.0, min(segundos, max(self.duracao - 1.0, 0.0)))
        self.cap.set(cv2.CAP_PROP_POS_MSEC, segundos * 1000.0)
        ok, quadro = self.cap.read()
        return quadro if ok else None

    def fechar(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.fechar()
