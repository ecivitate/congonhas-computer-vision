"""
Testes do relatório de horas (vagas/relatorio.py) e da hora do relógio por OCR
(vagas/relogio.py), com dados sintéticos: não precisam de vídeo nem do Tesseract.

    python -m tests.test_relatorio
"""

import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vagas import relatorio
from vagas.eventos import ENCOBERTA, extrair_eventos
from vagas.relogio import diferenca_mais_votada

H = 10.0 / 3600.0  # horas de uma amostra de 10 s


def perto(a, b, tol=1e-9):
    return abs(a - b) <= tol


def caso():
    """
    36 amostras de 10 s (6 min), começando às 23:57 do relógio.
    V1: GOL já estava lá no início e sai em 2 min; LATAM chega aos 3 min e sai aos 5.
    V6: AZUL chega em 1 min e continua no fim; 3 amostras escondidas por um overlay.
    """
    passo = 10.0
    tempos = [i * passo for i in range(36)]
    estados = {"V1": ["gol"] * 12 + [""] * 6 + ["latam"] * 12 + [""] * 6,
               "V6": [""] * 6 + ["azul"] * 30}
    vistos = {"V1": list(estados["V1"]),
              "V6": [""] * 6 + ["azul"] * 10 + [ENCOBERTA] * 3 + ["azul"] * 17}
    obs = {"video": "teste.mp4", "passo": passo, "tempos": tempos, "ids": ["V1", "V6"],
           "vistos": vistos, "hora0": 23 * 3600 + 57 * 60, "deslocamento": [1.0, -2.0, 0.5]}
    ocupacoes = [
        {"vaga": "V1", "companhia": "gol", "chegada_s": None, "saida_s": 120.0,
         "inicio_s": 0.0, "fim_s": 120.0, "votos": {"gol": 12}},
        {"vaga": "V6", "companhia": "azul", "chegada_s": 60.0, "saida_s": None,
         "inicio_s": 60.0, "fim_s": 360.0, "votos": {"azul": 27}},
        {"vaga": "V1", "companhia": "latam", "chegada_s": 180.0, "saida_s": 300.0,
         "inicio_s": 180.0, "fim_s": 300.0, "votos": {"latam": 12}},
    ]
    return obs, ocupacoes, estados


def testar_por_vaga():
    obs, ocupacoes, estados = caso()
    v1, v6 = relatorio.por_vaga(obs, ocupacoes, estados)
    assert v1["vaga"] == "V1" and v1["confiavel"] and not v6["confiavel"]
    assert perto(v1["horas_ocupada"], 24 * H) and perto(v1["fracao_ocupada"], 24 / 36)
    assert perto(v1["horas_gol"], 12 * H) and perto(v1["horas_latam"], 12 * H) and v1["horas_azul"] == 0
    assert (v1["avioes"], v1["chegadas"], v1["saidas"]) == (2, 1, 2)
    # só a LATAM chegou e saiu dentro do trecho: 2 min
    assert perto(v1["permanencia_media_min"], 2.0) and perto(v1["permanencia_max_min"], 2.0)
    assert (v6["avioes"], v6["chegadas"], v6["saidas"]) == (1, 1, 0)
    assert v6["permanencia_media_min"] is None
    assert perto(v6["horas_encoberta"], 3 * H) and perto(v6["horas_azul"], 30 * H)


def testar_por_companhia():
    obs, ocupacoes, estados = caso()
    linhas = {l["companhia"]: l for l in relatorio.por_companhia(obs, ocupacoes, estados)}
    assert "?" not in linhas  # sem ocupações sem companhia, a linha não aparece
    assert perto(linhas["azul"]["horas_aviao"], 30 * H)
    assert linhas["azul"]["horas_aviao_v1_v5"] == 0  # a V6 não está entre as confiáveis
    assert perto(linhas["gol"]["horas_aviao_v1_v5"], 12 * H)
    assert linhas["azul"]["maximo_ao_mesmo_tempo"] == 1 and perto(linhas["azul"]["media_ao_mesmo_tempo"], 30 / 36)
    assert linhas["outra"]["horas_aviao"] == 0 and linhas["outra"]["avioes"] == 0
    r = relatorio.calcular(obs, ocupacoes, estados)
    assert (r["chegadas"], r["saidas"], r["avioes"]) == (2, 2, 3)
    assert r["maximo_ao_mesmo_tempo"] == 2
    # as horas por vaga e por companhia são as mesmas, só agrupadas de outro jeito
    assert perto(sum(l["horas_ocupada"] for l in r["vagas"]), sum(l["horas_aviao"] for l in r["companhias"]))


def testar_por_hora():
    obs, ocupacoes, estados = caso()
    horas = relatorio.por_hora(obs, estados)
    # 23:57 a 00:03: a meia-noite separa duas horas de 3 min, na ordem certa
    assert [l["hora"] for l in horas] == ["23:00", "00:00"]
    assert [l["minutos"] for l in horas] == [3.0, 3.0]
    assert perto(horas[0]["gol"], 12 / 18) and perto(horas[0]["azul"], 12 / 18)
    assert perto(horas[1]["latam"], 12 / 18) and perto(horas[1]["azul"], 1.0)
    assert perto(horas[1]["total"], horas[1]["latam"] + horas[1]["azul"])


def testar_arquivos():
    obs, ocupacoes, estados = caso()
    r = relatorio.calcular(obs, ocupacoes, estados)
    texto = relatorio.markdown(r, obs, ocupacoes, {"fonte_hora": "teste", "deslocamento": obs["deslocamento"]})
    assert "| V6* |" in texto and "| V1 | LATAM | 00:00 | 00:02 | 2 min |" in texto
    assert "antes do início" in texto and "pelo menos 2 min" in texto and "depois do fim" in texto
    with tempfile.TemporaryDirectory() as pasta:
        arquivos = relatorio.salvar(r, obs, ocupacoes, estados, pasta, {"fonte_hora": "teste"})
        assert all(Path(a).exists() and Path(a).stat().st_size > 0 for a in arquivos)
        linhas = (Path(pasta) / "por_vaga.csv").read_text(encoding="utf-8").splitlines()
        assert linhas[0].startswith("vaga,horas_ocupada,fracao_ocupada,horas_gol") and len(linhas) == 3


def testar_com_eventos():
    """Do que foi visto até o relatório, passando pelos filtros de verdade."""
    passo = 10.0
    vistos = {"V2": [""] * 20 + ["gol"] * 40 + [""] * 20, "V3": ["azul"] * 80}
    obs = {"video": "x.mp4", "passo": passo, "tempos": [i * passo for i in range(80)],
           "ids": ["V2", "V3"], "vistos": vistos}
    p = {"janela_mediana": 30.0, "confirmar_chegada": 60.0, "confirmar_saida": 60.0}
    ocupacoes, estados = extrair_eventos(obs, p)
    r = relatorio.calcular(obs, ocupacoes, estados)
    v2, v3 = r["vagas"]
    assert perto(v2["horas_gol"], 40 * H) and perto(v2["permanencia_media_min"], 400 / 60)
    assert perto(v3["fracao_ocupada"], 1.0) and v3["chegadas"] == 0 and v3["saidas"] == 0


def testar_relogio():
    # hora0 = 12:24:10; leituras com 1 s de erro e uma leitura errada
    leituras = [(600.0, "12:34:10"), (1800.0, "12:54:11"), (3600.0, "13:24:10"),
                (5400.0, "18:00:00"), (7200.0, "14:24:09")]
    hora0, apoio = diferenca_mais_votada(leituras)
    assert apoio == 4 and abs(hora0 - (12 * 3600 + 24 * 60 + 10)) <= 1
    # perto da meia-noite: 23:59:58 e 00:00:01 concordam
    hora0, apoio = diferenca_mais_votada([(0.0, "23:59:58"), (10.0, "00:00:11"), (20.0, "00:00:18")])
    assert apoio == 3 and min(hora0, 86400 - hora0) <= 2
    # poucas leituras concordando: sem hora
    assert diferenca_mais_votada([(0.0, "10:00:00"), (100.0, "15:00:00")])[0] is None
    assert diferenca_mais_votada([]) == (None, 0)


if __name__ == "__main__":
    testar_por_vaga()
    testar_por_companhia()
    testar_por_hora()
    testar_arquivos()
    testar_com_eventos()
    testar_relogio()
    print("test_relatorio: ok")
