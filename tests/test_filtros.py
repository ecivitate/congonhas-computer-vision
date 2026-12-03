"""
Confere cada função de cv/filtros.py contra a função equivalente do OpenCV,
num quadro real do vídeo, e mede o tempo das duas.

    python -m tests.test_filtros

O OpenCV aqui é só o gabarito: o projeto usa as nossas implementações.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):  # permite rodar também com "python tests/test_filtros.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv import filtros
from cv.video import LeitorVideo

RAIZ = Path(__file__).resolve().parents[1]


def quadro_de_teste():
    videos = sorted((RAIZ / "data" / "raw_videos").glob("*.mp4"))
    if videos:
        with LeitorVideo(videos[0]) as leitor:
            quadro = leitor.quadro_em(3600)
        if quadro is not None:
            return quadro, f"{videos[0].name} em 01:00:00"
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8), (7, 7), 2)
    return img, "imagem sintética (nenhum vídeo encontrado)"


def cronometrar(funcao, *args, repeticoes=3):
    inicio = time.perf_counter()
    for _ in range(repeticoes):
        resultado = funcao(*args)
    return resultado, (time.perf_counter() - inicio) / repeticoes * 1000


def diferenca_hue(a, b):
    d = np.abs(a.astype(np.float32) - b.astype(np.float32))
    return np.minimum(d, 180 - d)


def main():
    quadro, origem = quadro_de_teste()
    print(f"Quadro de teste: {origem}  ({quadro.shape[1]}x{quadro.shape[0]})\n")

    cinza_cv = cv2.cvtColor(quadro, cv2.COLOR_BGR2GRAY)
    cinza_f = cinza_cv.astype(np.float32)
    rng = np.random.default_rng(42)
    kernel = rng.normal(size=(5, 5)).astype(np.float32)
    borda = cv2.BORDER_REFLECT_101

    linhas = []

    def registrar(nome, erro, tolerancia, t_nosso, t_cv):
        ok = erro <= tolerancia
        linhas.append((nome, erro, tolerancia, t_nosso, t_cv, ok))

    # cinza
    nosso, t1 = cronometrar(filtros.bgr_para_cinza, quadro)
    _, t2 = cronometrar(cv2.cvtColor, quadro, cv2.COLOR_BGR2GRAY)
    registrar("bgr_para_cinza", np.abs(np.round(nosso) - cinza_cv).max(), 1, t1, t2)

    # correlação e convolução com kernel 5x5 qualquer
    nosso, t1 = cronometrar(filtros.correlacao2d, cinza_f, kernel)
    ref, t2 = cronometrar(cv2.filter2D, cinza_f, -1, kernel, None, (-1, -1), 0, borda)
    registrar("correlacao2d 5x5", np.abs(nosso - ref).max() / np.abs(ref).max(), 1e-5, t1, t2)

    nosso, t1 = cronometrar(filtros.convolucao2d, cinza_f, kernel)
    ref = cv2.filter2D(cinza_f, -1, kernel[::-1, ::-1].copy(), None, (-1, -1), 0, borda)
    registrar("convolucao2d 5x5", np.abs(nosso - ref).max() / np.abs(ref).max(), 1e-5, t1, 0)

    # gaussiano
    nosso, t1 = cronometrar(filtros.suavizar_gaussiano, cinza_f, 2.0, 13)
    ref, t2 = cronometrar(cv2.GaussianBlur, cinza_f, (13, 13), 2.0, None, 2.0, borda)
    registrar("suavizar_gaussiano σ=2", np.abs(nosso - ref).max(), 1e-2, t1, t2)

    # Sobel
    (gx, gy), t1 = cronometrar(filtros.sobel, cinza_f)
    ref_x, t2 = cronometrar(cv2.Sobel, cinza_f, cv2.CV_32F, 1, 0, None, 3, 1, 0, borda)
    ref_y = cv2.Sobel(cinza_f, cv2.CV_32F, 0, 1, ksize=3, borderType=borda)
    erro = max(np.abs(gx - ref_x).max(), np.abs(gy - ref_y).max())
    registrar("sobel (gx, gy)", erro, 1e-3, t1, t2 * 2)

    # HSV (o OpenCV arredonda para inteiros; H é circular)
    nosso, t1 = cronometrar(filtros.bgr_para_hsv, quadro)
    ref, t2 = cronometrar(cv2.cvtColor, quadro, cv2.COLOR_BGR2HSV)
    nosso_int = np.round(nosso)
    com_cor = ref[..., 1] > 30            # o matiz só faz sentido com saturação
    erro_h = diferenca_hue(nosso_int[..., 0] % 180, ref[..., 0])[com_cor].max()
    erro_sv = np.abs(nosso_int[..., 1:] - ref[..., 1:]).max()
    registrar("bgr_para_hsv (H)", erro_h, 1, t1, t2)
    registrar("bgr_para_hsv (S, V)", erro_sv, 1, 0, 0)

    # histograma do matiz dentro de uma máscara
    mascara = ref[..., 1] > 60
    nosso, t1 = cronometrar(filtros.histograma, ref[..., 0], 18, (0, 180), mascara, False)
    m8 = mascara.astype(np.uint8)
    ref_hist, t2 = cronometrar(cv2.calcHist, [ref], [0], m8, [18], [0, 180])
    registrar("histograma (H, 18 bins)", np.abs(nosso - ref_hist.ravel()).max(), 0, t1, t2)

    # Otsu
    nosso, t1 = cronometrar(filtros.limiar_otsu, cinza_cv)
    (ref_t, _), t2 = cronometrar(cv2.threshold, cinza_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    registrar("limiar_otsu", abs(nosso - ref_t), 1, t1, t2)

    # morfologia
    binaria = cinza_cv > filtros.limiar_otsu(cinza_cv)
    b8 = binaria.astype(np.uint8)
    el = np.ones((5, 5), np.uint8)
    nosso, t1 = cronometrar(filtros.dilatar, binaria, 5)
    ref, t2 = cronometrar(cv2.dilate, b8, el)
    registrar("dilatar 5x5", int((nosso != ref.astype(bool)).sum()), 0, t1, t2)
    nosso, t1 = cronometrar(filtros.erodir, binaria, 5)
    ref, t2 = cronometrar(cv2.erode, b8, el)
    registrar("erodir 5x5", int((nosso != ref.astype(bool)).sum()), 0, t1, t2)

    print(f"{'função':26s} {'diferença máx.':>15s} {'tolerância':>11s} "
          f"{'nosso (ms)':>11s} {'OpenCV (ms)':>12s}  resultado")
    for nome, erro, tol, t_nosso, t_cv, ok in linhas:
        t_n = f"{t_nosso:11.1f}" if t_nosso else f"{'':11s}"
        t_c = f"{t_cv:12.1f}" if t_cv else f"{'':12s}"
        print(f"{nome:26s} {erro:15.6g} {tol:11g} {t_n} {t_c}  {'OK' if ok else 'FALHOU'}")

    falhas = [l[0] for l in linhas if not l[5]]
    print("\nTudo certo." if not falhas else f"\nFalharam: {', '.join(falhas)}")
    return 0 if not falhas else 1


if __name__ == "__main__":
    raise SystemExit(main())
