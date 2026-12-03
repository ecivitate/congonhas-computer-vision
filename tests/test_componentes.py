"""
Confere cv/componentes.py contra cv2.connectedComponentsWithStats.

    python -m tests.test_componentes
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv import filtros
from cv.componentes import rotular, estatisticas
from tests.test_filtros import quadro_de_teste


def mesma_particao(nossos, n_nossos, deles, n_deles):
    """Cada componente nosso corresponde a exatamente um do OpenCV, e vice-versa."""
    fg = nossos > 0
    if not np.array_equal(fg, deles > 0) or n_nossos != n_deles:
        return False
    pares = np.unique(np.stack([nossos[fg], deles[fg]], axis=1), axis=0)
    return len(pares) == n_nossos


def caso(nome, binaria):
    inicio = time.perf_counter()
    rot, n = rotular(binaria)
    est = estatisticas(rot, n)
    t_nosso = (time.perf_counter() - inicio) * 1000
    inicio = time.perf_counter()
    n_cv, rot_cv, stats_cv, _ = cv2.connectedComponentsWithStats(binaria.astype(np.uint8), connectivity=8)
    t_cv = (time.perf_counter() - inicio) * 1000
    n_cv -= 1  # o OpenCV conta o fundo
    areas_ok = sorted(e["area"] for e in est) == sorted(stats_cv[1:, cv2.CC_STAT_AREA].tolist())
    ok = mesma_particao(rot, n, rot_cv, n_cv) and areas_ok
    print(f"{nome:38s} componentes {n:5d} (OpenCV {n_cv:5d})  "
          f"nosso {t_nosso:7.1f} ms  OpenCV {t_cv:5.1f} ms  {'OK' if ok else 'FALHOU'}")
    return ok


def main():
    rng = np.random.default_rng(1)
    falhas = 0

    falhas += not caso("ruído aleatório 300x300 (40%)", rng.random((300, 300)) < 0.4)
    falhas += not caso("ruído aleatório 300x300 (60%)", rng.random((300, 300)) < 0.6)

    diagonal = np.zeros((50, 50), bool)
    np.fill_diagonal(diagonal, True)          # só conecta pela diagonal
    falhas += not caso("linha diagonal (vizinhança-8)", diagonal)

    quadro, origem = quadro_de_teste()
    hsv = filtros.bgr_para_hsv(quadro)
    saturados = (hsv[..., 1] > 100) & (hsv[..., 2] > 40)
    falhas += not caso("pixels saturados do quadro real", saturados)
    falhas += not caso("idem, depois de abertura 3x3", filtros.abrir(saturados, 3))

    print("\nTudo certo." if not falhas else f"\n{falhas} caso(s) falharam.")
    return 0 if not falhas else 1


if __name__ == "__main__":
    raise SystemExit(main())
