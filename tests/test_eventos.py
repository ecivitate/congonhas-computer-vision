"""
Testes dos filtros no tempo e da avaliação de eventos (vagas/eventos.py),
com sequências sintéticas (não precisam de vídeo).

    python -m tests.test_eventos
"""

import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vagas.eventos import (avaliar, eventos_do_gabarito, extrair_eventos, histerese,
                           lista_de_eventos, mediana_movel, sequencias)


def b(texto):
    return np.array([c == "1" for c in texto])


def testar_filtros():
    assert sequencias(b("0011100")) == [(False, 0, 2), (True, 2, 5), (False, 5, 7)]
    assert mediana_movel(b("00100"), 3).tolist() == b("00000").tolist()
    assert mediana_movel(b("11011"), 3).tolist() == b("11111").tolist()
    assert mediana_movel(b("0110110"), 1).tolist() == b("0110110").tolist()
    # buraco curto no meio de uma ocupação é absorvido
    assert histerese(b("111111001111"), 3, 3).tolist() == b("111111111111").tolist()
    # chegada e saída longas passam, com o instante da primeira amostra
    assert histerese(b("000001111100000"), 3, 3).tolist() == b("000001111100000").tolist()
    # ruído no começo: o estado inicial é o do primeiro trecho longo
    assert histerese(b("1000000"), 3, 3).tolist() == b("0000000").tolist()
    # um avião passando (2 amostras) não vira chegada
    assert histerese(b("0000110000"), 3, 3).tolist() == b("0000000000").tolist()
    # confirmações diferentes para chegada e saída
    assert histerese(b("00000001100"), 2, 5).tolist() == b("00000001111").tolist()
    # estado inicial: primeiro trecho com pelo menos min(k) amostras
    assert histerese(b("1111000000000"), 6, 3).tolist() == b("1111000000000").tolist()
    print("filtros: ok")


def testar_troca_de_companhia():
    from vagas.eventos import trocas_de_companhia
    vistos = ["gol"] * 20 + ["latam"] * 15
    assert trocas_de_companhia(vistos, 0, len(vistos), 6) == [20]
    # companhia alternando (classificação instável) não divide
    vistos = ["gol", "latam"] * 20
    assert trocas_de_companhia(vistos, 0, len(vistos), 6) == []
    # amostras vazias no meio não atrapalham; trecho curto demais não divide
    vistos = ["gol"] * 10 + [""] * 3 + ["azul"] * 2
    assert trocas_de_companhia(vistos, 0, len(vistos), 6) == []
    print("troca de companhia: ok")


def caso_sintetico():
    passo = 10.0
    tempos = [i * passo for i in range(40)]
    v1 = [""] * 10 + ["gol"] * 8 + [""] + ["gol"] * 3 + ["outra"] + ["gol"] * 7 + [""] * 10
    v2 = ["azul"] * 15 + [""] * 25
    obs = {"video": "teste.mp4", "passo": passo, "ids": ["V1", "V2"], "tempos": tempos,
           "vistos": {"V1": v1, "V2": v2}, "hora0": None, "expansao": 0.0}
    gab = {"inicio": 0.0, "fim": 390.0, "arquivo": "teste",
           "mudancas": {"V1": [(0.0, "vazia"), (100.0, "gol"), (300.0, "vazia")],
                        "V2": [(0.0, "azul"), (150.0, "vazia")]}}
    return obs, gab


def testar_eventos():
    obs, gab = caso_sintetico()
    p = {"janela_mediana": 30.0, "confirmar_chegada": 30.0, "confirmar_saida": 30.0}
    ocupacoes, estados = extrair_eventos(obs, p)
    assert len(ocupacoes) == 2, ocupacoes
    v2, v1 = ocupacoes  # ordenadas pelo início
    assert (v1["vaga"], v1["companhia"], v1["chegada_s"], v1["saida_s"]) == ("V1", "gol", 100.0, 300.0)
    assert (v2["vaga"], v2["companhia"], v2["chegada_s"], v2["saida_s"]) == ("V2", "azul", None, 150.0)
    assert estados["V1"][18] == "gol"  # a amostra perdida no meio foi preenchida
    assert [e["tipo"] for e in lista_de_eventos(ocupacoes)] == ["chegada", "saida", "saida"]
    assert len(eventos_do_gabarito(gab)) == 3

    r = avaliar(obs, ocupacoes, estados, gab)
    assert r["amostras"]["acuracia_filtrada"] == 1.0
    assert r["amostras"]["acuracia_bruta"] < 1.0
    assert r["chegada"]["certos"] == 1 and r["saida"]["certos"] == 2
    assert r["chegada"]["companhia_certa"] == 1.0
    assert r["contagem"]["chegada"]["gabarito"]["gol"] == 1

    # chegada detectada na vaga do lado: só conta como certa no critério da vaga vizinha
    gab["mudancas"]["V2"] = [(0.0, "vazia"), (100.0, "gol"), (300.0, "vazia")]
    gab["mudancas"]["V1"] = [(0.0, "vazia")]
    r = avaliar(obs, ocupacoes, estados, gab)
    assert r["chegada"]["certos"] == 0 and r["chegada"]["certos_vaga_vizinha"] == 1
    assert r["chegada"]["certos_por_companhia"] == 1   # a companhia bate, a vaga não importa
    # recorte de trecho depois de filtrar: sem efeito de borda
    from vagas.eventos import recortar_trecho
    obs, gab = caso_sintetico()
    ocupacoes, estados = extrair_eventos(obs, p)
    trecho, ocup_t, est_t = recortar_trecho(obs, ocupacoes, estados, 120.0, 250.0)
    assert trecho["tempos"][0] == 120.0 and trecho["tempos"][-1] == 250.0
    assert sorted((o["vaga"], o["chegada_s"], o["saida_s"]) for o in ocup_t) == [("V1", None, None), ("V2", None, 150.0)]
    assert est_t["V1"][0] == "gol"
    print("eventos e avaliação: ok")


if __name__ == "__main__":
    testar_filtros()
    testar_troca_de_companhia()
    testar_eventos()
