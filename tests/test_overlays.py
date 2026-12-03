"""
Testes dos overlays que aparecem e somem (vagas/overlays.py) e de como as
amostras encobertas entram nos filtros (vagas/eventos.py). Dados sintéticos.

    python -m tests.test_overlays
"""

import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vagas.eventos import ENCOBERTA, extrair_eventos, preencher_encobertas
from vagas.overlays import ncc, presentes, vagas_encobertas


def testar_ncc_e_presenca():
    rng = np.random.default_rng(0)
    modelo = rng.uniform(0, 255, size=(40, 60))
    assert abs(ncc(modelo, modelo) - 1) < 1e-9
    assert abs(ncc(modelo, 255 - modelo) + 1) < 1e-9          # negativo da imagem
    assert abs(ncc(modelo, 0.5 * modelo + 30) - 1) < 1e-9     # não liga para brilho e contraste
    assert ncc(modelo, np.full_like(modelo, 90)) == 0.0         # região lisa

    quadro = rng.uniform(0, 255, size=(120, 160, 3)).astype(np.uint8)
    overlay = {"nome": "teste", "retangulo": [20, 30, 80, 70], "ncc_minima": 0.6}
    overlay["imagem_modelo"] = 0.299 * quadro[30:70, 20:80, 2] + 0.587 * quadro[30:70, 20:80, 1] \
        + 0.114 * quadro[30:70, 20:80, 0]
    assert [o["nome"] for o in presentes(quadro, [overlay])] == ["teste"]
    outro = rng.uniform(0, 255, size=quadro.shape).astype(np.uint8)
    assert presentes(outro, [overlay]) == []

    cfg = {"vagas": [{"id": "V1", "pontos": [[25, 35], [75, 35], [75, 65], [25, 65]]},
                     {"id": "V2", "pontos": [[70, 35], [130, 35], [130, 65], [70, 65]]}]}
    assert vagas_encobertas(cfg, overlay, quadro.shape) == {"V1"}  # V2 só tem uma pontinha embaixo
    print("NCC e presença do overlay: ok")


def testar_amostras_encobertas():
    E = ENCOBERTA
    assert preencher_encobertas([E, "gol", E, E, "", E]) == ["gol", "gol", "gol", "gol", "", ""]
    assert preencher_encobertas([E, E]) == ["", ""]

    p = {"janela_mediana": 50.0, "confirmar_chegada": 180.0, "confirmar_saida": 120.0}
    tempos = [i * 10.0 for i in range(64)]
    obs = {"video": "t.mp4", "passo": 10.0, "ids": ["V1"], "tempos": tempos, "hora0": None, "expansao": 0.0}

    # avião parado com o banner por cima: a ocupação segue inteira e o voto ignora o banner
    obs["vistos"] = {"V1": ["gol"] * 30 + [E] * 4 + ["gol"] * 30}
    ocupacoes, _ = extrair_eventos(obs, p)
    assert len(ocupacoes) == 1 and ocupacoes[0]["companhia"] == "gol"
    assert ocupacoes[0]["votos"] == {"gol": 60}

    # vaga vazia com o banner por 4 min: continua vazia (sem chegada falsa)
    obs["vistos"] = {"V1": [""] * 20 + [E] * 24 + [""] * 20}
    ocupacoes, _ = extrair_eventos(obs, p)
    assert ocupacoes == []
    print("amostras encobertas nos filtros: ok")


if __name__ == "__main__":
    testar_ncc_e_presenca()
    testar_amostras_encobertas()
