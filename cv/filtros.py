"""
Filtros e operações básicas de imagem, implementados com NumPy.

Nada aqui usa o OpenCV. Ele só aparece em tests/test_filtros.py, como
referência para conferir se cada função dá o mesmo resultado.

Convenções:
- imagens coloridas chegam em BGR (é como o OpenCV lê os vídeos);
- as funções devolvem float32, para não perder precisão nas contas;
- a borda é tratada por reflexão sem repetir o pixel da borda
  (gfedcb|abcdefgh|gfedcba), a mesma do BORDER_REFLECT_101 do OpenCV.
"""

import numpy as np


# ============================================================
# CONVERSÕES DE COR
# ============================================================

def bgr_para_cinza(img_bgr):
    """Luminância Y = 0,299 R + 0,587 G + 0,114 B (padrão ITU-R BT.601)."""
    img = np.asarray(img_bgr, dtype=np.float32)
    return 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]


def bgr_para_hsv(img_bgr):
    """
    Converte BGR (0-255) para HSV na convenção do OpenCV para 8 bits:
    H em [0, 180) (graus divididos por 2), S e V em [0, 255].

    V = max(R, G, B)
    S = (V - min) / V
    H depende de qual canal é o máximo (setor do hexágono de cores).
    """
    img = np.asarray(img_bgr, dtype=np.float32)
    b, g, r = img[..., 0], img[..., 1], img[..., 2]

    v = img.max(axis=-1)
    delta = v - img.min(axis=-1)

    s = np.where(v > 0, 255.0 * delta / np.maximum(v, 1e-6), 0.0)

    d = np.maximum(delta, 1e-6)
    tem_cor = delta > 0
    max_r = tem_cor & (v == r)
    max_g = tem_cor & (v == g) & ~max_r
    max_b = tem_cor & ~max_r & ~max_g

    h = np.zeros_like(v)
    h = np.where(max_r, 60.0 * (g - b) / d, h)
    h = np.where(max_g, 120.0 + 60.0 * (b - r) / d, h)
    h = np.where(max_b, 240.0 + 60.0 * (r - g) / d, h)
    h = np.where(h < 0, h + 360.0, h)

    return np.stack([h / 2.0, s, v], axis=-1).astype(np.float32)


# ============================================================
# CORRELAÇÃO E CONVOLUÇÃO
# ============================================================

def _pad_reflexivo(img, py, px):
    """Aumenta a imagem py linhas e px colunas de cada lado, refletindo a borda."""
    pad = [(py, py), (px, px)] + [(0, 0)] * (img.ndim - 2)
    return np.pad(img, pad, mode="reflect")


def correlacao2d(img, kernel):
    """
    Correlação 2D: cada pixel de saída é a soma dos produtos do kernel
    pela vizinhança do pixel.

    Em vez de percorrer pixel a pixel (lento em Python), somamos uma cópia
    deslocada da imagem inteira para cada coeficiente do kernel. Para um
    kernel k x k isso são k² operações vetorizadas sobre a imagem toda.
    Funciona com imagens de 1 canal ou de vários canais.
    """
    kernel = np.asarray(kernel, dtype=np.float32)
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("Use kernels de tamanho ímpar (3x3, 5x5, ...).")

    img = np.asarray(img, dtype=np.float32)
    altura, largura = img.shape[:2]
    py, px = kh // 2, kw // 2
    expandida = _pad_reflexivo(img, py, px)

    saida = np.zeros_like(img, dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            coef = kernel[i, j]
            if coef != 0.0:
                saida += coef * expandida[i:i + altura, j:j + largura]
    return saida


def convolucao2d(img, kernel):
    """Convolução = correlação com o kernel girado 180 graus."""
    kernel = np.asarray(kernel, dtype=np.float32)
    return correlacao2d(img, kernel[::-1, ::-1])


# ============================================================
# SUAVIZAÇÃO
# ============================================================

def kernel_gaussiano_1d(sigma, tamanho=None):
    """Gaussiana amostrada e normalizada para somar 1. Tamanho padrão: 6σ + 1."""
    if tamanho is None:
        tamanho = int(2 * np.ceil(3 * sigma) + 1)
    x = np.arange(tamanho, dtype=np.float64) - tamanho // 2
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)


def suavizar_gaussiano(img, sigma, tamanho=None):
    """
    Filtro gaussiano separável: uma passada horizontal e outra vertical.
    Dá o mesmo resultado do kernel 2D (que é o produto externo dos dois 1D),
    com 2k operações por pixel em vez de k².
    """
    k = kernel_gaussiano_1d(sigma, tamanho)
    horizontal = correlacao2d(img, k[np.newaxis, :])
    return correlacao2d(horizontal, k[:, np.newaxis])


# ============================================================
# GRADIENTE
# ============================================================

SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float32)

SOBEL_Y = SOBEL_X.T.copy()


def sobel(img_cinza):
    """Derivadas aproximadas em x e em y (operador de Sobel 3x3)."""
    return correlacao2d(img_cinza, SOBEL_X), correlacao2d(img_cinza, SOBEL_Y)


def magnitude_gradiente(gx, gy):
    """Intensidade da borda em cada pixel: sqrt(gx² + gy²)."""
    return np.sqrt(gx * gx + gy * gy)


def densidade_bordas(magnitude, limiar, mascara=None):
    """Fração dos pixels (dentro da máscara) com gradiente acima do limiar."""
    bordas = magnitude > limiar
    if mascara is None:
        return float(bordas.mean())
    total = int(mascara.sum())
    return float(bordas[mascara].sum()) / total if total else 0.0


# ============================================================
# HISTOGRAMA E LIMIARIZAÇÃO
# ============================================================

def histograma(valores, bins, intervalo, mascara=None, normalizar=True):
    """
    Histograma com bins de mesmo tamanho em [inicio, fim).
    Com normalizar=True, devolve a fração de pixels em cada bin.
    """
    valores = np.asarray(valores, dtype=np.float32)
    valores = valores[mascara] if mascara is not None else valores.ravel()

    inicio, fim = intervalo
    idx = np.floor((valores - inicio) / (fim - inicio) * bins).astype(np.int64)
    idx = idx[(idx >= 0) & (idx < bins)]

    hist = np.bincount(idx, minlength=bins).astype(np.float32)
    if normalizar and hist.sum() > 0:
        hist /= hist.sum()
    return hist


def limiar_otsu(img_cinza_uint8):
    """
    Método de Otsu: escolhe o limiar t que maximiza a variância entre as
    duas classes (pixels <= t e pixels > t).

    σ²_B(t) = (μ_T·ω(t) - μ(t))² / (ω(t)·(1 - ω(t)))
    """
    img = np.asarray(img_cinza_uint8)
    if img.dtype != np.uint8:
        img = np.clip(np.round(img), 0, 255).astype(np.uint8)

    p = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    p /= p.sum()

    omega = np.cumsum(p)                  # probabilidade da classe 0 até t
    mu = np.cumsum(p * np.arange(256))    # média acumulada até t
    mu_total = mu[-1]

    denominador = omega * (1.0 - omega)
    variancia_entre = np.zeros(256)
    valido = denominador > 1e-12
    variancia_entre[valido] = (
        (mu_total * omega[valido] - mu[valido]) ** 2 / denominador[valido]
    )
    return int(np.argmax(variancia_entre))


# ============================================================
# MORFOLOGIA (imagens binárias)
# ============================================================

def _dilatar_linha(b, raio, eixo):
    """Dilatação por um segmento de 2·raio+1 pixels na horizontal (eixo 1) ou vertical (eixo 0)."""
    saida = b.copy()
    for d in range(1, raio + 1):
        if eixo == 1:
            saida[:, d:] |= b[:, :-d]
            saida[:, :-d] |= b[:, d:]
        else:
            saida[d:, :] |= b[:-d, :]
            saida[:-d, :] |= b[d:, :]
    return saida


def dilatar(binaria, tamanho=3):
    """
    Dilatação com elemento estruturante quadrado tamanho x tamanho.
    O quadrado é separável: dilatar por uma linha horizontal e depois por uma
    vertical dá o mesmo resultado, com 2·tamanho operações em vez de tamanho².
    """
    b = np.asarray(binaria, dtype=bool)
    r = tamanho // 2
    return _dilatar_linha(_dilatar_linha(b, r, 1), r, 0)


def erodir(binaria, tamanho=3):
    """
    Erosão com elemento estruturante quadrado, pela dualidade com a dilatação:
    erodir(b) = não dilatar(não b). Fora da imagem conta como 1.
    """
    return ~dilatar(~np.asarray(binaria, dtype=bool), tamanho)


def abrir(binaria, tamanho=3):
    """Abertura (erosão seguida de dilatação): remove pontos isolados."""
    return dilatar(erodir(binaria, tamanho), tamanho)


def fechar(binaria, tamanho=3):
    """Fechamento (dilatação seguida de erosão): fecha buracos pequenos."""
    return erodir(dilatar(binaria, tamanho), tamanho)
