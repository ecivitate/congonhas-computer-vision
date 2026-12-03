"""
Rotulação de componentes conexos (vizinhança-8) em imagem binária.

Algoritmo de duas passadas com union-find, aplicado sobre "corridas"
(trechos contínuos de pixels 1 numa mesma linha) em vez de pixel a pixel:

1. Em cada linha, acha as corridas [inicio, fim).
2. Duas corridas em linhas vizinhas pertencem ao mesmo componente se se
   tocam (contando a diagonal): inicio_a <= fim_b e inicio_b <= fim_a.
   Essas equivalências são juntadas com union-find.
3. Cada corrida recebe o rótulo da raiz do seu conjunto.

Como uma mancha tem poucas corridas por linha, o laço em Python fica
pequeno (milhares de corridas, não milhões de pixels).
"""

import numpy as np


def _corridas(binaria):
    b = np.asarray(binaria, dtype=bool)
    expandida = np.pad(b, ((0, 0), (1, 1))).astype(np.int8)
    d = np.diff(expandida, axis=1)
    linhas, inicios = np.nonzero(d == 1)
    _, fins = np.nonzero(d == -1)          # mesma ordem (linha a linha)
    return linhas, inicios, fins


def _raiz(pai, i):
    while pai[i] != i:
        pai[i] = pai[pai[i]]               # compressão de caminho
        i = pai[i]
    return i


def rotular(binaria):
    """
    Devolve (rotulos, n): rotulos é int32 do tamanho da imagem, 0 no fundo e
    1..n nos componentes.
    """
    b = np.asarray(binaria, dtype=bool)
    linhas, inicios, fins = _corridas(b)
    n_corridas = len(linhas)
    rotulos = np.zeros(b.shape, dtype=np.int32)
    if n_corridas == 0:
        return rotulos, 0

    pai = list(range(n_corridas))

    # índice da primeira corrida de cada linha
    primeira = np.searchsorted(linhas, np.arange(b.shape[0] + 1))

    for y in range(1, b.shape[0]):
        a0, a1 = primeira[y - 1], primeira[y]      # corridas da linha de cima
        c0, c1 = primeira[y], primeira[y + 1]      # corridas da linha atual
        if a0 == a1 or c0 == c1:
            continue
        i, j = a0, c0
        while i < a1 and j < c1:
            # tocam-se (vizinhança-8)?  fins são exclusivos
            if inicios[j] <= fins[i] and inicios[i] <= fins[j]:
                ri, rj = _raiz(pai, i), _raiz(pai, j)
                if ri != rj:
                    pai[max(ri, rj)] = min(ri, rj)
            # avança a corrida que termina primeiro
            if fins[i] < fins[j]:
                i += 1
            else:
                j += 1

    raizes = np.array([_raiz(pai, k) for k in range(n_corridas)])
    _, compacto = np.unique(raizes, return_inverse=True)
    compacto = compacto + 1

    for k in range(n_corridas):
        rotulos[linhas[k], inicios[k]:fins[k]] = compacto[k]
    return rotulos, int(compacto.max())


def estatisticas(rotulos, n):
    """
    Para cada componente 1..n: área, caixa (x0, y0, x1, y1 inclusivos),
    centroide (cx, cy) e base (centro x da caixa, linha mais baixa).
    """
    ys, xs = np.nonzero(rotulos)
    rot = rotulos[ys, xs]
    area = np.bincount(rot, minlength=n + 1)[1:]
    soma_x = np.bincount(rot, weights=xs, minlength=n + 1)[1:]
    soma_y = np.bincount(rot, weights=ys, minlength=n + 1)[1:]

    x0 = np.full(n + 1, np.iinfo(np.int32).max); x1 = np.full(n + 1, -1)
    y0 = np.full(n + 1, np.iinfo(np.int32).max); y1 = np.full(n + 1, -1)
    np.minimum.at(x0, rot, xs); np.maximum.at(x1, rot, xs)
    np.minimum.at(y0, rot, ys); np.maximum.at(y1, rot, ys)

    saida = []
    for k in range(1, n + 1):
        if area[k - 1] == 0:
            continue
        saida.append({
            "rotulo": k,
            "area": int(area[k - 1]),
            "caixa": (int(x0[k]), int(y0[k]), int(x1[k]), int(y1[k])),
            "centroide": (soma_x[k - 1] / area[k - 1], soma_y[k - 1] / area[k - 1]),
            "base": ((x0[k] + x1[k]) / 2.0, float(y1[k])),
        })
    return saida
