"""
Testes da homografia (geometria/homografia.py) contra o OpenCV, com dados sintéticos.

    python -m tests.test_homografia
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geometria.homografia import (aplicar, erros_de_reprojecao, estimar_homografia, transformar_imagem,
                                  transladar, validacao_cruzada)

H_VERDADEIRA = np.array([[0.62, -0.35, 210.0],
                         [0.18, 1.45, -95.0],
                         [0.00021, 0.0019, 1.0]])


def testar_estimativa():
    rng = np.random.default_rng(0)
    origem = rng.uniform([0, 250], [1280, 650], size=(12, 2))
    destino = aplicar(H_VERDADEIRA, origem)

    # sem ruído: recupera H exatamente
    H = estimar_homografia(origem, destino)
    assert np.allclose(H, H_VERDADEIRA, rtol=1e-6, atol=1e-8), H
    assert erros_de_reprojecao(H, origem, destino).max() < 1e-6

    # com ruído de 1 pixel: igual à solução de mínimos quadrados do OpenCV (método 0 = DLT)
    ruidoso = destino + rng.normal(0, 1.0, destino.shape)
    H = estimar_homografia(origem, ruidoso)
    H_cv, _ = cv2.findHomography(origem, ruidoso, 0)
    teste = rng.uniform([0, 250], [1280, 650], size=(200, 2))
    dif = np.abs(aplicar(H, teste) - aplicar(H_cv, teste)).max()
    print(f"  diferença para o cv2.findHomography: {dif:.3f} px")
    assert dif < 0.5

    # um par marcado errado aparece na validação cruzada
    errado = ruidoso.copy()
    errado[5] += [40, -25]
    loo = validacao_cruzada(origem, errado)
    assert int(np.argmax(loo)) == 5, loo
    print(f"  validação cruzada: par errado com erro {loo[5]:.0f} px, os outros até {np.delete(loo, 5).max():.1f} px")

    # deslocamento do vídeo em relação à referência
    Hv = transladar(H_VERDADEIRA, 2.5, -70.0)
    assert np.allclose(aplicar(Hv, origem + [2.5, -70.0]), destino)
    print("estimativa: ok")


def testar_transformacao():
    rng = np.random.default_rng(1)
    img = (rng.uniform(0, 255, size=(120, 160, 3))).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 2)
    H = np.array([[0.9, 0.12, 8.0], [-0.05, 1.1, 5.0], [0.0004, 0.0008, 1.0]])
    inicio = time.perf_counter()
    nossa, mascara = transformar_imagem(img, H, 180, 150)
    t_nossa = time.perf_counter() - inicio
    ref = cv2.warpPerspective(img, H, (180, 150), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    # compara longe da borda (lá o OpenCV mistura com o fundo de outro jeito)
    interior = cv2.erode(mascara.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    dif = np.abs(nossa.astype(int) - ref.astype(int))[interior]
    print(f"  warp: diferença média {dif.mean():.3f}, máxima {dif.max()} (em 0-255), {t_nossa * 1000:.0f} ms")
    assert dif.max() <= 2
    print("transformação: ok")


if __name__ == "__main__":
    testar_estimativa()
    testar_transformacao()
