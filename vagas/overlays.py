"""
Overlays que aparecem e somem na live (por exemplo, o banner da maquete da Azul
que cobre a V1 por uns 30 s a cada 5 min no video1BQ).

Uma máscara fixa não serve: a vaga ficaria cega o tempo todo. Em vez disso, cada
quadro é comparado com um modelo do banner por correlação cruzada normalizada
(NCC) na posição fixa dele na tela:

    NCC = média( (a - média(a)) / desvio(a) * (b - média(b)) / desvio(b) )

O banner é um gráfico fixo e opaco: com ele na tela a NCC dá 1,00; sem ele, no
máximo 0,19 nos 4 vídeos. O limiar fica em 0,6. Quando ele está presente, as
vagas cuja área fica pelo menos metade embaixo dele são "não observadas" nessa
amostra (valor "?" nas observações): os filtros mantêm o estado anterior e o
voto da companhia ignora a amostra.

Configuração em config/overlays_dinamicos.json, com o modelo (imagem) ao lado.
Para criar o modelo de um overlay novo a partir de um quadro em que ele aparece:

    python -m vagas.overlays --video video1BQ --tempo 01:38:40 --nome banner_maquete_azul --retangulo 0 258 360 462
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv import filtros
from cv.video import LeitorVideo, hms_para_segundos, ler_imagem, salvar_imagem
from vagas import regioes

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO = RAIZ / "config" / "overlays_dinamicos.json"
NCC_MINIMA = 0.6
FRACAO_ENCOBERTA = 0.5


def carregar():
    """Lista de overlays: nome, retangulo [x0, y0, x1, y1] (tela, fim exclusivo), modelo (cinza)."""
    if not CAMINHO.exists():
        return []
    lista = json.loads(CAMINHO.read_text(encoding="utf-8"))
    for o in lista:
        o["imagem_modelo"] = filtros.bgr_para_cinza(ler_imagem(RAIZ / o["modelo"])).astype(np.float64)
    return lista


def ncc(a, b):
    """Correlação cruzada normalizada entre duas imagens cinza do mesmo tamanho (-1 a 1)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    da, db = a.std(), b.std()
    if da < 1e-6 or db < 1e-6:
        return 0.0
    return float((((a - a.mean()) / da) * ((b - b.mean()) / db)).mean())


def presentes(quadro, overlays):
    """Overlays que estão na tela neste quadro."""
    achados = []
    if not overlays:
        return achados
    cinza = filtros.bgr_para_cinza(quadro).astype(np.float64)
    for o in overlays:
        x0, y0, x1, y1 = o["retangulo"]
        if ncc(cinza[y0:y1, x0:x1], o["imagem_modelo"]) >= o.get("ncc_minima", NCC_MINIMA):
            achados.append(o)
    return achados


def vagas_encobertas(cfg_video, overlay, forma, fracao=FRACAO_ENCOBERTA):
    """Vagas com pelo menos `fracao` da área embaixo do retângulo do overlay."""
    x0, y0, x1, y1 = overlay["retangulo"]
    ret = np.zeros(forma[:2], dtype=bool)
    ret[y0:y1, x0:x1] = True
    escondidas = set()
    for vaga in cfg_video["vagas"]:
        m = regioes.mascara_vaga(cfg_video, forma, vaga["id"]).astype(bool)
        if m.sum() and (m & ret).sum() / m.sum() >= fracao:
            escondidas.add(vaga["id"])
    return escondidas


class Verificador:
    """Diz, para cada quadro de um vídeo, quais vagas estão encobertas por algum overlay."""

    def __init__(self, cfg_video, forma):
        self.overlays = carregar()
        self.por_overlay = {o["nome"]: vagas_encobertas(cfg_video, o, forma) for o in self.overlays}

    def encobertas(self, quadro):
        escondidas = set()
        for o in presentes(quadro, self.overlays):
            escondidas |= self.por_overlay[o["nome"]]
        return escondidas


def criar_modelo(video, tempo, nome, retangulo, ncc_minima=NCC_MINIMA):
    """Recorta o overlay de um quadro em que ele aparece e registra em config/overlays_dinamicos.json."""
    leitor = LeitorVideo(video)
    quadro = leitor.quadro_em(tempo)
    leitor.fechar()
    x0, y0, x1, y1 = retangulo
    caminho_modelo = Path("config") / f"overlay_{nome}.png"
    salvar_imagem(RAIZ / caminho_modelo, quadro[y0:y1, x0:x1])
    lista = json.loads(CAMINHO.read_text(encoding="utf-8")) if CAMINHO.exists() else []
    lista = [o for o in lista if o["nome"] != nome]
    lista.append({"nome": nome, "retangulo": [int(v) for v in retangulo],
                  "modelo": str(caminho_modelo).replace("\\", "/"), "ncc_minima": ncc_minima})
    CAMINHO.write_text(json.dumps(lista, ensure_ascii=False, indent=1), encoding="utf-8")
    return caminho_modelo


def main():
    from vagas.definir_regioes import encontrar_video

    parser = argparse.ArgumentParser(description="Cria o modelo de um overlay que aparece e some.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--tempo", required=True, help="hh:mm:ss de um quadro em que o overlay aparece")
    parser.add_argument("--nome", required=True)
    parser.add_argument("--retangulo", type=int, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    args = parser.parse_args()
    caminho = criar_modelo(encontrar_video(args.video), hms_para_segundos(args.tempo), args.nome, args.retangulo)
    print(f"Modelo salvo em {caminho}; configuração em {CAMINHO.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
