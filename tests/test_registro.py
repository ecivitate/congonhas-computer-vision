"""
Confere geometria/registro.py:

1. deslocamento conhecido, criado por nós recortando a mesma imagem em dois
   lugares (resposta exata);
2. vídeos reais, comparando com cv2.phaseCorrelate.

    python -m tests.test_registro
"""

import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):  # permite rodar também com "python tests/test_registro.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv.video import LeitorVideo
from geometria.registro import correlacao_de_fase

RAIZ = Path(__file__).resolve().parents[1]
PASTA = RAIZ / "data" / "raw_videos"

# faixa de prédios e cidade, longe dos painéis da live
Y0, Y1, X0, X1 = 180, 470, 700, 1250


def quadro(nome_parcial, segundos=3600):
    video = next((p for p in sorted(PASTA.glob("*.mp4")) if nome_parcial in p.name), None)
    if video is None:
        return None, None
    with LeitorVideo(video) as leitor:
        return leitor.quadro_em(segundos), video.name


def teste_sintetico(base):
    falhas = 0
    for dx, dy in [(7, -12), (-25, 40), (0, 3)]:
        ref = base[100:600, 100:1000]
        img = base[100 - dy:600 - dy, 100 - dx:1000 - dx]   # ref deslocada de (dx, dy)
        ex, ey, pico = correlacao_de_fase(ref, img)
        ok = abs(ex - dx) < 0.5 and abs(ey - dy) < 0.5
        falhas += not ok
        print(f"  esperado ({dx:4d}, {dy:4d})  estimado ({ex:7.2f}, {ey:7.2f})  "
              f"pico {pico:.2f}  {'OK' if ok else 'FALHOU'}")
    return falhas


def main():
    ref, nome_ref = quadro("30-07")
    if ref is None:
        print("Vídeo de 30/07 não encontrado em data/raw_videos.")
        return 1

    print(f"1) Deslocamento conhecido (recortes de {nome_ref}):")
    falhas = teste_sintetico(ref)

    print("\n2) Vídeos reais contra 30/07, na faixa de prédios (comparação com o OpenCV):")
    for parte in ("14-08", "15-08", "video1BQ"):
        img, nome = quadro(parte)
        if img is None:
            print(f"  {parte}: vídeo não encontrado")
            continue
        a, b = ref[Y0:Y1, X0:X1], img[Y0:Y1, X0:X1]
        dx, dy, pico = correlacao_de_fase(a, b)
        ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
        janela = cv2.createHanningWindow((ga.shape[1], ga.shape[0]), cv2.CV_32F)
        (cx, cy), _ = cv2.phaseCorrelate(ga, gb, janela)
        ok = abs(dx - cx) < 1.0 and abs(dy - cy) < 1.0
        falhas += not ok
        print(f"  {parte:9s} nosso ({dx:6.1f}, {dy:6.1f}) pico {pico:.2f} | "
              f"OpenCV ({cx:6.1f}, {cy:6.1f})  {'OK' if ok else 'DIFERENTE'}")

    print("\nTudo certo." if not falhas else f"\n{falhas} caso(s) com problema.")
    return 0 if not falhas else 1


if __name__ == "__main__":
    raise SystemExit(main())
