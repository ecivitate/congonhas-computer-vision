"""
Registro entre vídeos por correlação de fase (implementada com a FFT do NumPy).

Por que precisamos disso: a câmera não ficou sempre no mesmo lugar. O vídeo
video1BQ (de fevereiro) está deslocado uns 70 pixels na vertical em relação
aos vídeos de julho e agosto. As vagas e a homografia são marcadas uma vez só,
no quadro de referência, e transferidas para cada vídeo somando o
deslocamento estimado aqui.

Ideia (teorema do deslocamento de Fourier): se img(x, y) = ref(x - dx, y - dy),
então F_img = F_ref · exp(-i2π(u·dx/W + v·dy/H)). O espectro cruzado
normalizado R = F_img · conj(F_ref) / |F_img · conj(F_ref)| só tem a parte de
fase, e a transformada inversa de R é um pico (impulso) na posição (dx, dy).
"""

import numpy as np

from cv.filtros import bgr_para_cinza, suavizar_gaussiano


def _preparar(img, mascara):
    """Cinza, média zero dentro da máscara e janela de Hanning (evita bordas falsas)."""
    cinza = bgr_para_cinza(img) if img.ndim == 3 else np.asarray(img, dtype=np.float32)
    altura, largura = cinza.shape
    peso = np.outer(np.hanning(altura), np.hanning(largura)).astype(np.float32)
    if mascara is not None:
        # suaviza a borda da máscara para o recorte não virar uma "aresta" na FFT
        peso *= np.clip(suavizar_gaussiano(mascara.astype(np.float32), sigma=5), 0, 1)
    media = (cinza * peso).sum() / max(peso.sum(), 1e-6)
    return (cinza - media) * peso


def _subpixel(r, iy, ix):
    """Refina o pico com uma parábola em cada eixo (3 pontos em volta do máximo)."""
    altura, largura = r.shape

    def ajuste(esq, centro, dir_):
        den = esq - 2 * centro + dir_
        return 0.0 if abs(den) < 1e-12 else 0.5 * (esq - dir_) / den

    dy = ajuste(r[(iy - 1) % altura, ix], r[iy, ix], r[(iy + 1) % altura, ix])
    dx = ajuste(r[iy, (ix - 1) % largura], r[iy, ix], r[iy, (ix + 1) % largura])
    return dx, dy


def correlacao_de_fase(ref, img, mascara=None):
    """
    Estima (dx, dy, pico): um ponto (x, y) do quadro de referência aparece em
    (x + dx, y + dy) no outro quadro. `pico` vai de 0 a 1 e mede a confiança
    (acima de ~0,1 já é um alinhamento claro).

    mascara: True onde a imagem deve ser usada (áreas estáticas, sem overlays).
    """
    a = _preparar(ref, mascara)
    b = _preparar(img, mascara)

    fa = np.fft.fft2(a)
    fb = np.fft.fft2(b)
    cruzado = fb * np.conj(fa)
    cruzado /= np.maximum(np.abs(cruzado), 1e-12)
    r = np.real(np.fft.ifft2(cruzado))

    iy, ix = np.unravel_index(np.argmax(r), r.shape)
    sub_x, sub_y = _subpixel(r, iy, ix)

    altura, largura = r.shape
    dy = iy if iy <= altura // 2 else iy - altura   # deslocamentos negativos
    dx = ix if ix <= largura // 2 else ix - largura
    return float(dx + sub_x), float(dy + sub_y), float(r[iy, ix])


def deslocamento_entre_videos(quadro_ref, quadro, cfg, margem=100):
    """
    Deslocamento do quadro de um vídeo em relação ao quadro de referência.

    Usa as áreas marcadas como estáticas, cada uma ampliada em `margem`
    pixels para todos os lados: se a câmera andou 70 px, o conteúdo de uma
    área pequena sai dela no outro vídeo, e a margem garante que ele continue
    dentro da janela comparada. Os overlays ficam de fora.
    """
    from vagas import regioes

    forma = quadro_ref.shape
    altura, largura = forma[:2]
    if cfg.get("estatico"):
        mascara = np.zeros((altura, largura), dtype=bool)
        for pontos in regioes.poligonos(cfg, "estatico"):
            x0, y0 = np.floor(pontos.min(axis=0)).astype(int) - margem
            x1, y1 = np.ceil(pontos.max(axis=0)).astype(int) + margem + 1
            mascara[max(y0, 0):min(y1, altura), max(x0, 0):min(x1, largura)] = True
    else:
        mascara = np.ones((altura, largura), dtype=bool)
    mascara &= regioes.mascara_valida(cfg, forma)

    # recorta só a área útil: o deslocamento é o mesmo, e a janela de Hanning
    # passa a valorizar as áreas estáticas em vez do quadro inteiro
    ys, xs = np.nonzero(mascara)
    if len(ys) == 0:
        raise ValueError("A máscara de áreas estáticas está vazia.")
    y0, y1 = max(ys.min() - 20, 0), min(ys.max() + 21, forma[0])
    x0, x1 = max(xs.min() - 20, 0), min(xs.max() + 21, forma[1])
    return correlacao_de_fase(quadro_ref[y0:y1, x0:x1], quadro[y0:y1, x0:x1],
                              mascara[y0:y1, x0:x1])
