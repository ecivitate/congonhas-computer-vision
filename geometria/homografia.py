"""
Homografia entre dois planos, feita à mão (só NumPy):

  - estimar_homografia: DLT normalizado (Hartley). Cada par de pontos
    (x, y) <-> (u, v) dá duas equações lineares nos 9 elementos de H; com 4 ou
    mais pares, a solução de mínimos quadrados com ||h|| = 1 é o vetor singular
    direito do menor valor singular (SVD). Antes, os pontos de cada imagem são
    transladados e escalados (centroide na origem, distância média sqrt(2)),
    o que deixa o sistema bem condicionado.
  - erros_de_reprojecao e validacao_cruzada: o quanto H erra em cada ponto,
    usando todos os pares ou deixando cada par de fora (mais honesto).
  - transformar_imagem: "warp" por mapeamento inverso com interpolação
    bilinear (para cada pixel de saída, H^-1 diz de onde ler na imagem de origem).

Aqui o uso é levar o chão do pátio, visto de lado pela câmera, para a vista de
cima da imagem de satélite (perspectiva inversa). Só vale para pontos NO CHÃO:
a cauda de um avião, a uns 10 m de altura, cai em outro lugar.
"""

import numpy as np


def _homogeneos(pontos):
    pontos = np.asarray(pontos, dtype=np.float64).reshape(-1, 2)
    return np.hstack([pontos, np.ones((len(pontos), 1))])


def normalizacao(pontos):
    """Matriz T (3x3) que leva o centroide à origem e a distância média a sqrt(2)."""
    pontos = np.asarray(pontos, dtype=np.float64).reshape(-1, 2)
    centro = pontos.mean(axis=0)
    dist = np.sqrt(((pontos - centro) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / dist if dist > 0 else 1.0
    return np.array([[s, 0, -s * centro[0]],
                     [0, s, -s * centro[1]],
                     [0, 0, 1.0]])


def aplicar(H, pontos):
    """Aplica H a pontos (N x 2) e volta para coordenadas cartesianas."""
    p = _homogeneos(pontos) @ np.asarray(H, dtype=np.float64).T
    return p[:, :2] / p[:, 2:3]


def estimar_homografia(origem, destino):
    """
    H (3x3, com H[2,2] = 1) tal que destino ~ H @ origem, por DLT normalizado.
    Precisa de pelo menos 4 pares, sem 3 deles alinhados.
    """
    origem = np.asarray(origem, dtype=np.float64).reshape(-1, 2)
    destino = np.asarray(destino, dtype=np.float64).reshape(-1, 2)
    if len(origem) < 4 or len(origem) != len(destino):
        raise ValueError("A homografia precisa de pelo menos 4 pares de pontos.")
    T1, T2 = normalizacao(origem), normalizacao(destino)
    a = aplicar(T1, origem)
    b = aplicar(T2, destino)

    # duas linhas por par:  [ -x -y -1  0  0  0  u*x u*y u ]
    #                       [  0  0  0 -x -y -1  v*x v*y v ]
    n = len(a)
    A = np.zeros((2 * n, 9))
    x, y = a[:, 0], a[:, 1]
    u, v = b[:, 0], b[:, 1]
    A[0::2, 0:3] = np.column_stack([-x, -y, -np.ones(n)])
    A[0::2, 6:9] = np.column_stack([u * x, u * y, u])
    A[1::2, 3:6] = np.column_stack([-x, -y, -np.ones(n)])
    A[1::2, 6:9] = np.column_stack([v * x, v * y, v])

    _, valores, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T2) @ Hn @ T1     # desfaz as normalizações
    return H / H[2, 2]


def erros_de_reprojecao(H, origem, destino):
    """Distância (em pixels do destino) entre H(origem) e o destino marcado, por par."""
    return np.sqrt(((aplicar(H, origem) - np.asarray(destino, dtype=np.float64)) ** 2).sum(axis=1))


def validacao_cruzada(origem, destino):
    """
    Erro de cada par quando ele fica FORA da estimativa (leave-one-out).
    Um par com erro muito maior que os outros provavelmente foi marcado errado.
    Precisa de pelo menos 5 pares.
    """
    origem = np.asarray(origem, dtype=np.float64).reshape(-1, 2)
    destino = np.asarray(destino, dtype=np.float64).reshape(-1, 2)
    erros = []
    for i in range(len(origem)):
        resto = np.arange(len(origem)) != i
        H = estimar_homografia(origem[resto], destino[resto])
        erros.append(float(erros_de_reprojecao(H, origem[i:i + 1], destino[i:i + 1])[0]))
    return np.array(erros)


def transladar(H, dx, dy):
    """
    H para um vídeo deslocado de (dx, dy) em relação à referência: um ponto p do
    vídeo corresponde a p - (dx, dy) na referência, então H_video = H @ T(-dx, -dy).
    """
    T = np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1.0]])
    return np.asarray(H, dtype=np.float64) @ T


def transformar_imagem(img, H, largura, altura, fundo=0):
    """
    Imagem de saída (altura x largura) com out(u, v) = img(H^-1 (u, v)).
    Mapeamento inverso + interpolação bilinear; o que cai fora da origem fica `fundo`.
    Devolve (saida, mascara) — mascara é True onde havia imagem de origem.
    """
    img = np.asarray(img)
    Hinv = np.linalg.inv(np.asarray(H, dtype=np.float64))
    vs, us = np.mgrid[0:altura, 0:largura]
    destino = np.stack([us.ravel(), vs.ravel(), np.ones(us.size)], axis=0).astype(np.float64)
    origem = Hinv @ destino
    w = origem[2]
    valido_w = np.abs(w) > 1e-12
    x = np.where(valido_w, origem[0] / np.where(valido_w, w, 1), -1)
    y = np.where(valido_w, origem[1] / np.where(valido_w, w, 1), -1)

    h_img, w_img = img.shape[:2]
    dentro = valido_w & (w > 0) & (x >= 0) & (y >= 0) & (x <= w_img - 1) & (y <= h_img - 1)
    x0 = np.clip(np.floor(x).astype(np.int64), 0, w_img - 1)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, h_img - 1)
    x1 = np.clip(x0 + 1, 0, w_img - 1)
    y1 = np.clip(y0 + 1, 0, h_img - 1)
    fx = np.clip(x - x0, 0, 1)
    fy = np.clip(y - y0, 0, 1)

    imgf = img.astype(np.float64)
    if imgf.ndim == 2:
        imgf = imgf[..., None]
    a = imgf[y0, x0]
    b = imgf[y0, x1]
    c = imgf[y1, x0]
    d = imgf[y1, x1]
    fx, fy = fx[:, None], fy[:, None]
    valor = (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy)
    valor[~dentro] = fundo

    saida = valor.reshape(altura, largura, -1)
    if img.ndim == 2:
        saida = saida[..., 0]
    if np.issubdtype(img.dtype, np.integer):
        saida = np.clip(np.round(saida), 0, np.iinfo(img.dtype).max).astype(img.dtype)
    return saida, dentro.reshape(altura, largura)
